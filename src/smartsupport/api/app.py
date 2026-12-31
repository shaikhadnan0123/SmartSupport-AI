"""FastAPI service for SmartSupport AI ticket intelligence, PII redaction, and feedback."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError

from smartsupport.api.dashboard import DASHBOARD_HTML
from smartsupport.api.schemas import (
    AgentFeedbackRequest,
    AgentFeedbackResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    SlaRiskResponse,
    TicketPredictRequest,
    TicketPredictResponse,
)
from smartsupport.api.security import (
    InMemoryRateLimiter,
    client_identifier,
    verify_admin_key,
    verify_api_key,
)
from smartsupport.config import get_project_root, load_project_env
from smartsupport.modeling.predictor import SmartSupportPredictor
from smartsupport.monitoring.drift import compute_drift_report
from smartsupport.services.draft_adapter import AzureOpenAIDraftAdapter, DraftReplyAdapter
from smartsupport.services.language_ai import TicketEnrichmentService
from smartsupport.services.sla_rules import compute_sla_risk
from smartsupport.storage.database import TicketLogStore

logger = logging.getLogger("smartsupport.api")


def _load_json_if_exists(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def create_app(
    *,
    predictor: SmartSupportPredictor | None = None,
    store: TicketLogStore | None = None,
    enrichment_service: TicketEnrichmentService | None = None,
    draft_adapter: DraftReplyAdapter | None = None,
    champions_path: Path | None = None,
    leaderboard_path: Path | None = None,
    drift_baseline_path: Path | None = None,
    rate_limit_requests: int = 120,
    rate_limit_window_sec: int = 60,
) -> FastAPI:
    """Create and configure the FastAPI application with injectable components."""
    load_project_env()
    root = get_project_root()
    portable_champ = root / "dist" / "hf-model" / "champions.json"
    default_champ = (
        portable_champ
        if portable_champ.exists()
        else (root / "reports" / "models" / "champions.json")
    )
    env_champ = os.environ.get("SMARTSUPPORT_CHAMPIONS_PATH", "").strip()
    champ_file = champions_path or (Path(env_champ) if env_champ else default_champ)

    model_repo = os.environ.get("SMARTSUPPORT_MODEL_REPO", "").strip()
    model_revision = os.environ.get("SMARTSUPPORT_MODEL_REVISION", "").strip() or None
    model_cache_raw = os.environ.get("SMARTSUPPORT_MODEL_CACHE_DIR", "").strip()
    model_cache_dir = Path(model_cache_raw) if model_cache_raw else None
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    lb_file = leaderboard_path or (root / "reports" / "models" / "model_ladder_results.json")
    drift_file = drift_baseline_path or (root / "reports" / "drift" / "baseline_stats.json")
    q_conf_threshold = float(os.environ.get("SMARTSUPPORT_QUEUE_CONF_THRESHOLD", "0.45"))
    p_conf_threshold = float(os.environ.get("SMARTSUPPORT_PRIORITY_CONF_THRESHOLD", "0.52"))

    active_predictor = predictor
    if active_predictor is None:
        if champions_path is None and model_repo:
            try:
                active_predictor = SmartSupportPredictor.from_huggingface_hub(
                    repo_id=model_repo,
                    revision=model_revision,
                    cache_dir=model_cache_dir,
                    token=hf_token,
                    queue_confidence_threshold=q_conf_threshold,
                    priority_confidence_threshold=p_conf_threshold,
                )
            except FileNotFoundError as exc:
                logger.warning(
                    "Configured HF model repo '%s' missing artifacts: %s",
                    model_repo,
                    exc,
                )
        elif champ_file.exists():
            try:
                active_predictor = SmartSupportPredictor.from_champion_manifest(
                    champ_file,
                    queue_confidence_threshold=q_conf_threshold,
                    priority_confidence_threshold=p_conf_threshold,
                )
            except FileNotFoundError as exc:
                logger.warning(
                    "Champion manifest found at %s, but model artifact weights are unavailable: %s",
                    champ_file,
                    exc,
                )

    active_store = store or TicketLogStore()
    active_enrichment = enrichment_service or TicketEnrichmentService()
    active_draft_adapter = draft_adapter or AzureOpenAIDraftAdapter()
    limiter = InMemoryRateLimiter(
        max_requests=rate_limit_requests, window_seconds=rate_limit_window_sec
    )

    api = FastAPI(
        title="SmartSupport AI — Enterprise Ticket Intelligence API",
        version="0.1.0",
        description=(
            "Predicts ticket queue, priority, calibrated confidence with human-review gating, "
            "transparent rule-based SLA risk, PII-redacted logging, sentiment, key phrases, "
            "model version traceability, and agent feedback capture."
        ),
    )

    default_cors_origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
    status_to_error_code = {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        413: "payload_too_large",
        422: "validation_error",
        429: "rate_limit_exceeded",
        503: "service_unavailable",
    }

    def _error_payload(
        code: str,
        message: str,
        details: object | None = None,
    ) -> dict[str, Any]:
        return {"error": {"code": code, "message": message, "details": details}}

    def _resolve_cors_origins() -> list[str]:
        raw = os.environ.get("SMARTSUPPORT_CORS_ORIGINS", "")
        parsed = [origin.strip() for origin in raw.split(",") if origin.strip()]
        filtered: list[str] = []
        for origin in parsed:
            if origin == "*":
                logging.getLogger(__name__).warning(
                    "Ignoring wildcard '*' in SMARTSUPPORT_CORS_ORIGINS; use explicit origins."
                )
                continue
            filtered.append(origin)
        return filtered or default_cors_origins

    def _positive_int_env(name: str, default: int) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            return default
        return value if value > 0 else default

    def _is_predictor_ready() -> bool:
        pred = api.state.predictor
        if pred is None:
            return False
        queue_pred = getattr(pred, "queue_predictor", None)
        priority_pred = getattr(pred, "priority_predictor", None)
        return bool(
            queue_pred is not None
            and getattr(queue_pred, "labels", None)
            and priority_pred is not None
            and getattr(priority_pred, "labels", None)
        )

    @api.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        default_code = status_to_error_code.get(exc.status_code, f"http_{exc.status_code}")
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            code = str(exc.detail.get("code") or default_code)
            message = str(exc.detail.get("message") or "Request failed.")
            details = exc.detail.get("details")
        else:
            code = default_code
            message = str(exc.detail) if exc.detail is not None else "Request failed."
            details = None
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(code=code, message=message, details=details),
            headers=exc.headers,
        )

    @api.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        cleaned_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "")),
                "type": str(err.get("type", "")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                code="validation_error",
                message="Request validation failed.",
                details=cleaned_errors,
            ),
        )

    @api.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger(__name__).exception(
            "Unhandled exception in SmartSupport API.",
            exc_info=exc,
        )
        return JSONResponse(
            status_code=500,
            content=_error_payload(
                code="internal_server_error",
                message="An unexpected internal error occurred.",
                details=None,
            ),
        )

    cors_origins = _resolve_cors_origins()
    api.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    api.state.predictor = active_predictor
    api.state.store = active_store
    api.state.enrichment = active_enrichment
    api.state.draft_adapter = active_draft_adapter
    api.state.champions_file = champ_file
    api.state.leaderboard_file = lb_file
    api.state.drift_baseline_file = drift_file
    api.state.limiter = limiter

    def _require_predictor() -> SmartSupportPredictor:
        pred = api.state.predictor
        if pred is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Trained champion models not loaded. "
                    "Run `python scripts/train_ladder.py` first."
                ),
            )
        return pred

    def _run_single_prediction(req: TicketPredictRequest) -> TicketPredictResponse:
        pred = _require_predictor()
        t0 = time.perf_counter()

        model_out = pred.predict_formatted_texts([req.subject], [req.body])[0]
        # Redact PII BEFORE logging or storing anywhere.
        enrich = api.state.enrichment.enrich(model_out["formatted_text"])
        sla = compute_sla_risk(
            priority=model_out["priority"],
            queue=model_out["queue"],
            ticket_age_hours=req.ticket_age_hours,
            sentiment=enrich.sentiment,
        )

        draft_status: dict[str, Any] | None = None
        if req.include_draft_reply:
            d_res = api.state.draft_adapter.generate_draft(
                redacted_text=enrich.redacted_text,
                queue=model_out["queue"],
                priority=model_out["priority"],
            )
            draft_status = {
                "enabled": d_res.enabled,
                "status": d_res.status,
                "draft_reply": d_res.draft_reply,
                "reason": d_res.reason,
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        prediction_id = str(uuid.uuid4())
        word_count = len(enrich.redacted_text.split())
        char_count = len(enrich.redacted_text)

        api.state.store.log_prediction(
            {
                "prediction_id": prediction_id,
                "redacted_text": enrich.redacted_text,
                "pii_detected": enrich.pii_detected,
                "pii_entity_count": len(enrich.pii_entities),
                "queue_pred": model_out["queue"],
                "queue_confidence": model_out["queue_confidence"],
                "priority_pred": model_out["priority"],
                "priority_confidence": model_out["priority_confidence"],
                "sla_risk_level": sla.risk_level,
                "sla_risk_score": sla.risk_score,
                "needs_human_review": model_out["needs_human_review"],
                "sentiment": enrich.sentiment,
                "key_phrases": enrich.key_phrases,
                "queue_model_version": model_out["queue_model_version"],
                "priority_model_version": model_out["priority_model_version"],
                "latency_ms": latency_ms,
                "text_word_count": word_count,
                "text_char_count": char_count,
            }
        )

        logger.info(
            json.dumps(
                {
                    "event": "ticket_predicted",
                    "prediction_id": prediction_id,
                    "queue": model_out["queue"],
                    "priority": model_out["priority"],
                    "pii_detected": enrich.pii_detected,
                    "needs_human_review": model_out["needs_human_review"],
                    "redacted_preview": enrich.redacted_text[:120],
                }
            )
        )

        return TicketPredictResponse(
            prediction_id=prediction_id,
            queue=model_out["queue"],
            queue_confidence=model_out["queue_confidence"],
            priority=model_out["priority"],
            priority_confidence=model_out["priority_confidence"],
            sla_risk=SlaRiskResponse(
                risk_score=sla.risk_score,
                risk_level=sla.risk_level,
                target_response_hours=sla.target_response_hours,
                basis=sla.basis,
                reasons=sla.reasons,
            ),
            needs_human_review=model_out["needs_human_review"],
            review_reasons=model_out["review_reasons"],
            pii_detected=enrich.pii_detected,
            pii_entities=enrich.pii_entities,
            redacted_text=enrich.redacted_text,
            sentiment=enrich.sentiment,
            sentiment_scores=enrich.sentiment_scores,
            key_phrases=enrich.key_phrases,
            enrichment_provider=enrich.provider,
            queue_model_version=model_out["queue_model_version"],
            priority_model_version=model_out["priority_model_version"],
            latency_ms=latency_ms,
            draft_reply_status=draft_status,
        )

    @api.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return DASHBOARD_HTML

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/ready")
    def ready() -> dict[str, Any]:
        if not _is_predictor_ready():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "models_not_ready",
                    "message": "Champion queue and priority models are not loaded.",
                    "details": None,
                },
            )
        pred = api.state.predictor
        return {
            "status": "ready",
            "models_loaded": True,
            "queue_model": (
                f"{pred.queue_predictor.model_name}:v{pred.queue_predictor.model_version}"
            ),
            "priority_model": (
                f"{pred.priority_predictor.model_name}:v{pred.priority_predictor.model_version}"
            ),
        }

    @api.get("/model-info", dependencies=[Depends(verify_admin_key)])
    def model_info(request: Request) -> dict[str, Any]:
        api.state.limiter.check(client_identifier(request))
        pred = _require_predictor()
        champions = pred.loaded_manifest or _load_json_if_exists(api.state.champions_file) or {}
        leaderboard = _load_json_if_exists(api.state.leaderboard_file) or []
        return {
            "active_champions": {
                "model_source": pred.model_source,
                "queue": {
                    "model_name": pred.queue_predictor.model_name,
                    "model_version": pred.queue_predictor.model_version,
                    "mlflow_run_id": pred.queue_predictor.mlflow_run_id,
                    "labels": pred.queue_predictor.labels,
                },
                "priority": {
                    "model_name": pred.priority_predictor.model_name,
                    "model_version": pred.priority_predictor.model_version,
                    "mlflow_run_id": pred.priority_predictor.mlflow_run_id,
                    "labels": pred.priority_predictor.labels,
                },
                "confidence_threshold": pred.confidence_threshold,
                "queue_confidence_threshold": pred.queue_confidence_threshold,
                "priority_confidence_threshold": pred.priority_confidence_threshold,
            },
            "champions_manifest": champions,
            "leaderboard": leaderboard,
        }

    @api.post(
        "/predict",
        response_model=TicketPredictResponse,
        dependencies=[Depends(verify_api_key)],
    )
    def predict_ticket(request: Request, body: TicketPredictRequest) -> TicketPredictResponse:
        api.state.limiter.check(client_identifier(request))
        return _run_single_prediction(body)

    @api.post(
        "/predict/batch",
        response_model=BatchPredictResponse,
        dependencies=[Depends(verify_api_key)],
    )
    def predict_batch(request: Request, body: BatchPredictRequest) -> BatchPredictResponse:
        api.state.limiter.check(client_identifier(request))
        t0 = time.perf_counter()
        results = [_run_single_prediction(item) for item in body.tickets]
        return BatchPredictResponse(
            count=len(results),
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            predictions=results,
        )

    @api.post(
        "/predict/csv",
        response_model=BatchPredictResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def predict_csv(
        request: Request,
        file: Annotated[UploadFile, File(...)],
    ) -> BatchPredictResponse:
        api.state.limiter.check(client_identifier(request))
        max_bytes = _positive_int_env("SMARTSUPPORT_CSV_MAX_BYTES", 524288)
        max_rows = _positive_int_env("SMARTSUPPORT_CSV_MAX_ROWS", 50)

        chunks: list[bytes] = []
        total_bytes = 0
        chunk_size = min(65536, max_bytes + 1)
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail={
                        "code": "csv_too_large",
                        "message": (
                            f"CSV upload exceeds maximum allowed size of {max_bytes} bytes."
                        ),
                        "details": {"max_bytes": max_bytes},
                    },
                )
            chunks.append(chunk)

        text = b"".join(chunks).decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or "body" not in reader.fieldnames:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "invalid_csv_header",
                    "message": "CSV must include a 'body' header column.",
                    "details": {"fieldnames": reader.fieldnames or []},
                },
            )

        items: list[TicketPredictRequest] = []
        errors: list[dict[str, object]] = []
        total_rows_seen = 0
        truncated = False

        for row_idx, row in enumerate(reader, start=1):
            total_rows_seen += 1
            if len(items) >= max_rows:
                truncated = True
                continue
            body_val = (row.get("body") or "").strip()
            subj_val = (row.get("subject") or "").strip() or None
            age_raw = (row.get("ticket_age_hours") or "").strip()
            try:
                age_val = float(age_raw) if age_raw else 0.0
            except ValueError:
                errors.append(
                    {
                        "row": row_idx,
                        "message": f"Invalid numeric ticket_age_hours: {age_raw!r}.",
                    }
                )
                continue
            if age_val != age_val or age_val in (float("inf"), float("-inf")):
                errors.append(
                    {
                        "row": row_idx,
                        "message": "ticket_age_hours must be a finite number.",
                    }
                )
                continue
            try:
                items.append(
                    TicketPredictRequest(
                        subject=subj_val,
                        body=body_val,
                        ticket_age_hours=age_val,
                    )
                )
            except ValidationError as exc:
                err_msg = exc.errors()[0]["msg"] if exc.errors() else "Invalid row values."
                errors.append({"row": row_idx, "message": str(err_msg)})

        if not items:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "no_valid_csv_rows",
                    "message": "CSV contained no valid rows with a usable 'body' value.",
                    "details": {"total_rows_seen": total_rows_seen, "errors": errors},
                },
            )

        t0 = time.perf_counter()
        results = [_run_single_prediction(item) for item in items]
        return BatchPredictResponse(
            count=len(results),
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            predictions=results,
            truncated=truncated,
            total_rows_seen=total_rows_seen,
            errors=errors,
        )

    @api.post(
        "/feedback",
        response_model=AgentFeedbackResponse,
        dependencies=[Depends(verify_api_key)],
    )
    def submit_feedback(
        request: Request,
        payload: AgentFeedbackRequest,
    ) -> AgentFeedbackResponse:
        api.state.limiter.check(client_identifier(request))
        corrected_queue = (
            payload.corrected_queue.strip() if payload.corrected_queue is not None else None
        ) or None
        corrected_priority = (
            payload.corrected_priority.strip() if payload.corrected_priority is not None else None
        ) or None

        if not corrected_queue and not corrected_priority:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "empty_feedback",
                    "message": "Provide at least one of corrected_queue or corrected_priority.",
                    "details": None,
                },
            )

        if not _is_predictor_ready():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "models_not_ready",
                    "message": "Champion models must be loaded to validate feedback labels.",
                    "details": None,
                },
            )

        allowed_queues = list(api.state.predictor.queue_predictor.labels)
        allowed_priorities = list(api.state.predictor.priority_predictor.labels)
        invalid_fields: list[dict[str, object]] = []
        if corrected_queue is not None and corrected_queue not in allowed_queues:
            invalid_fields.append(
                {
                    "field": "corrected_queue",
                    "value": corrected_queue,
                    "allowed_labels": allowed_queues,
                }
            )
        if corrected_priority is not None and corrected_priority not in allowed_priorities:
            invalid_fields.append(
                {
                    "field": "corrected_priority",
                    "value": corrected_priority,
                    "allowed_labels": allowed_priorities,
                }
            )
        if invalid_fields:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "code": "invalid_feedback_label",
                    "message": "Corrected label does not match active champion labels.",
                    "details": {"invalid_fields": invalid_fields},
                },
            )

        try:
            saved = api.state.store.save_feedback(
                prediction_id=payload.prediction_id,
                corrected_queue=corrected_queue,
                corrected_priority=corrected_priority,
                reviewer_id=payload.reviewer_id,
                agent_notes=payload.agent_notes,
            )
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "code": "prediction_not_found",
                    "message": str(exc),
                    "details": {"prediction_id": payload.prediction_id},
                },
            ) from exc
        return AgentFeedbackResponse(**saved)

    @api.get("/feedback/export", dependencies=[Depends(verify_admin_key)])
    def export_feedback(request: Request) -> dict[str, Any]:
        api.state.limiter.check(client_identifier(request))
        rows = api.state.store.fetch_feedback_dataset()
        return {"count": len(rows), "records": rows}

    @api.get("/metrics/summary", dependencies=[Depends(verify_admin_key)])
    def metrics_summary(request: Request) -> dict[str, Any]:
        api.state.limiter.check(client_identifier(request))
        stats = api.state.store.get_summary_stats()
        recent = api.state.store.fetch_recent_predictions(limit=200)
        baseline = _load_json_if_exists(api.state.drift_baseline_file)
        drift = (
            compute_drift_report(baseline=baseline, recent_logs=recent)
            if baseline is not None
            else {"status": "baseline_not_generated", "sample_count": len(recent)}
        )
        return {
            "stats": stats,
            "drift": drift,
        }

    return api


app = create_app()
