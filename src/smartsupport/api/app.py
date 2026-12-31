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
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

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
from smartsupport.api.security import InMemoryRateLimiter, client_identifier, verify_api_key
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
    default_champ = root / "reports" / "models" / "champions.json"
    champ_file = champions_path or Path(
        os.environ.get("SMARTSUPPORT_CHAMPIONS_PATH", str(default_champ))
    )
    lb_file = leaderboard_path or (root / "reports" / "models" / "model_ladder_results.json")
    drift_file = drift_baseline_path or (root / "reports" / "drift" / "baseline_stats.json")
    q_conf_threshold = float(os.environ.get("SMARTSUPPORT_QUEUE_CONF_THRESHOLD", "0.45"))
    p_conf_threshold = float(os.environ.get("SMARTSUPPORT_PRIORITY_CONF_THRESHOLD", "0.52"))

    active_predictor = predictor
    if active_predictor is None and champ_file.exists():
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

    cors_origins = [
        o.strip()
        for o in os.environ.get("SMARTSUPPORT_CORS_ORIGINS", "*").split(",")
        if o.strip()
    ]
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
    def health() -> dict[str, Any]:
        loaded = api.state.predictor is not None
        return {
            "status": "ok" if loaded else "degraded",
            "models_loaded": loaded,
            "queue_model": (
                f"{api.state.predictor.queue_predictor.model_name}:v{api.state.predictor.queue_predictor.model_version}"
                if loaded
                else None
            ),
            "priority_model": (
                f"{api.state.predictor.priority_predictor.model_name}:v{api.state.predictor.priority_predictor.model_version}"
                if loaded
                else None
            ),
        }

    @api.get("/model-info")
    def model_info() -> dict[str, Any]:
        pred = _require_predictor()
        champions = _load_json_if_exists(api.state.champions_file) or {}
        leaderboard = _load_json_if_exists(api.state.leaderboard_file) or []
        return {
            "active_champions": {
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
        raw_bytes = await file.read()
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        items: list[TicketPredictRequest] = []
        for row in reader:
            body_val = (row.get("body") or "").strip()
            if not body_val:
                continue
            subj_val = (row.get("subject") or "").strip() or None
            age_raw = row.get("ticket_age_hours")
            age_val = float(age_raw) if age_raw else 0.0
            items.append(
                TicketPredictRequest(subject=subj_val, body=body_val, ticket_age_hours=age_val)
            )
            if len(items) >= 50:
                break
        if not items:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="CSV contained no valid rows with a non-empty 'body' column.",
            )
        t0 = time.perf_counter()
        results = [_run_single_prediction(item) for item in items]
        return BatchPredictResponse(
            count=len(results),
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            predictions=results,
        )

    @api.post(
        "/feedback",
        response_model=AgentFeedbackResponse,
        dependencies=[Depends(verify_api_key)],
    )
    def submit_feedback(payload: AgentFeedbackRequest) -> AgentFeedbackResponse:
        if not payload.corrected_queue and not payload.corrected_priority:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide at least one of corrected_queue or corrected_priority.",
            )
        try:
            saved = api.state.store.save_feedback(
                prediction_id=payload.prediction_id,
                corrected_queue=payload.corrected_queue,
                corrected_priority=payload.corrected_priority,
                reviewer_id=payload.reviewer_id,
                agent_notes=payload.agent_notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return AgentFeedbackResponse(**saved)

    @api.get("/feedback/export", dependencies=[Depends(verify_api_key)])
    def export_feedback() -> dict[str, Any]:
        rows = api.state.store.fetch_feedback_dataset()
        return {"count": len(rows), "records": rows}

    @api.get("/metrics/summary")
    def metrics_summary() -> dict[str, Any]:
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
            "recent_predictions": recent[:10],
        }

    return api


app = create_app()
