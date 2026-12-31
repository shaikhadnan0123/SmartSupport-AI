"""Pure-Python helpers backing the public Streamlit Community Cloud demo.

Keeps Hugging Face pinned loading, SHA-256 verification, offline local fallback,
PII redaction, rule-based SLA assessment, bounded Batch CSV parsing, reports JSON
loading, and feedback validation modular and unit-testable without a running server.
"""

from __future__ import annotations

import csv
import io
import json
import os
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from smartsupport.config import get_project_root
from smartsupport.modeling.predictor import SmartSupportPredictor
from smartsupport.monitoring.drift import compute_drift_report
from smartsupport.services.language_ai import TicketEnrichmentService
from smartsupport.services.sla_rules import compute_sla_risk

DEFAULT_HF_MODEL_REPO = "Adnan014/smartsupport-ai-ticket-classifier"
DEFAULT_HF_MODEL_REVISION = "4333cdb8dc4af612fda0720568daba1e94d951b9"
DEMO_PII_BANNER = "Portfolio demo — do not enter real customer PII."
MAX_CSV_BYTES = 524_288
MAX_CSV_ROWS = 50
KEEP_PREDICTED_OPTION = "-- keep predicted --"


@dataclass(frozen=True)
class LoadedDemoBundle:
    """Loaded champion bundle plus provenance metadata for UI status badges."""

    predictor: SmartSupportPredictor
    source_mode: str
    model_source: str
    repo_id: str
    revision: str
    fallback_reason: str | None = None


def _read_optional_config(key: str, secrets_obj: Any = None) -> str:
    """Read an optional setting from environment variables first, then Streamlit secrets."""
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    if secrets_obj is not None:
        try:
            secret_val = str(secrets_obj.get(key, "") or "").strip()
            if secret_val:
                return secret_val
        except Exception:
            return ""
    return ""


def _parse_float_setting(
    key: str,
    default: float,
    secrets_obj: Any = None,
) -> float:
    raw = _read_optional_config(key, secrets_obj=secrets_obj)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if 0.0 < value < 1.0 else default


def load_demo_predictor(
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    cache_dir: Path | None = None,
    local_manifest_path: Path | None = None,
    use_local_only: bool | None = None,
    secrets_obj: Any = None,
    project_root: Path | None = None,
) -> LoadedDemoBundle:
    """Load verified champions from pinned HF Hub revision, with local fallback for offline dev.

    Checksum mismatches (``ValueError``) fail loudly and never silently fall back to local files.
    """
    root = project_root or get_project_root()
    resolved_repo = (
        (repo_id or "").strip()
        or _read_optional_config("SMARTSUPPORT_MODEL_REPO", secrets_obj)
        or DEFAULT_HF_MODEL_REPO
    )
    resolved_rev = (
        (revision or "").strip()
        or _read_optional_config("SMARTSUPPORT_MODEL_REVISION", secrets_obj)
        or DEFAULT_HF_MODEL_REVISION
    )
    cache_raw = _read_optional_config("SMARTSUPPORT_MODEL_CACHE_DIR", secrets_obj)
    resolved_cache = cache_dir or (Path(cache_raw) if cache_raw else None)
    token = _read_optional_config("HF_TOKEN", secrets_obj) or None

    queue_thr = _parse_float_setting("SMARTSUPPORT_QUEUE_CONF_THRESHOLD", 0.45, secrets_obj)
    priority_thr = _parse_float_setting("SMARTSUPPORT_PRIORITY_CONF_THRESHOLD", 0.52, secrets_obj)

    manifest_candidate = local_manifest_path or (root / "dist" / "hf-model" / "champions.json")
    offline_env = _read_optional_config("SMARTSUPPORT_USE_LOCAL_BUNDLE", secrets_obj).lower()
    force_local = use_local_only if use_local_only is not None else offline_env in {"1", "true"}

    if force_local:
        if not manifest_candidate.is_file():
            raise FileNotFoundError(
                f"Local fallback bundle requested, but {manifest_candidate} was not found."
            )
        predictor = SmartSupportPredictor.from_champion_manifest(
            manifest_candidate,
            queue_confidence_threshold=queue_thr,
            priority_confidence_threshold=priority_thr,
        )
        return LoadedDemoBundle(
            predictor=predictor,
            source_mode="local_bundle",
            model_source=predictor.model_source,
            repo_id=resolved_repo,
            revision=resolved_rev,
            fallback_reason="SMARTSUPPORT_USE_LOCAL_BUNDLE enabled.",
        )

    try:
        predictor = SmartSupportPredictor.from_huggingface_hub(
            repo_id=resolved_repo,
            revision=resolved_rev,
            cache_dir=resolved_cache,
            token=token,
            queue_confidence_threshold=queue_thr,
            priority_confidence_threshold=priority_thr,
        )
        return LoadedDemoBundle(
            predictor=predictor,
            source_mode="huggingface_hub",
            model_source=predictor.model_source,
            repo_id=resolved_repo,
            revision=resolved_rev,
        )
    except ValueError:
        # Never swallow SHA-256 verification failures or invalid manifest structure.
        raise
    except Exception as exc:
        if manifest_candidate.is_file():
            predictor = SmartSupportPredictor.from_champion_manifest(
                manifest_candidate,
                queue_confidence_threshold=queue_thr,
                priority_confidence_threshold=priority_thr,
            )
            return LoadedDemoBundle(
                predictor=predictor,
                source_mode="local_fallback",
                model_source=predictor.model_source,
                repo_id=resolved_repo,
                revision=resolved_rev,
                fallback_reason=str(exc),
            )
        raise RuntimeError(
            f"Unable to load model bundle from '{resolved_repo}@{resolved_rev}' ({exc}), "
            f"and offline local bundle was not found at '{manifest_candidate}'."
        ) from exc


def validate_ticket_inputs(
    subject: str | None,
    body: str,
    ticket_age_hours: float,
) -> tuple[str | None, str, float]:
    """Validate and normalize single-ticket inputs cleanly before model inference."""
    clean_subj = subject.strip() if subject is not None else None
    if clean_subj == "":
        clean_subj = None
    if clean_subj is not None and len(clean_subj) > 300:
        raise ValueError("Subject must be at most 300 characters.")

    clean_body = (body or "").strip()
    if len(clean_body) < 5:
        raise ValueError("Ticket body must be at least 5 non-whitespace characters.")
    if len(clean_body) > 8000:
        raise ValueError("Ticket body must be at most 8000 characters.")

    age_val = float(ticket_age_hours)
    if age_val != age_val or age_val in (float("inf"), float("-inf")) or age_val < 0.0:
        raise ValueError("ticket_age_hours must be a finite number >= 0.")

    return clean_subj, clean_body, age_val


def analyze_single_ticket(
    *,
    predictor: SmartSupportPredictor,
    subject: str | None,
    body: str,
    ticket_age_hours: float = 0.0,
    enrichment_service: TicketEnrichmentService | None = None,
) -> dict[str, Any]:
    """Run prediction, PII redaction, sentiment/phrases, and rule-based SLA scoring."""
    clean_subj, clean_body, age_val = validate_ticket_inputs(subject, body, ticket_age_hours)
    svc = enrichment_service or TicketEnrichmentService(use_azure=False)

    pred = predictor.predict_formatted_texts([clean_subj], [clean_body])[0]
    enrichment = svc.enrich(pred["formatted_text"])
    sla = compute_sla_risk(
        priority=pred["priority"],
        queue=pred["queue"],
        ticket_age_hours=age_val,
        sentiment=enrichment.sentiment,
    )

    q_probs_sorted = sorted(
        pred["queue_probabilities"].items(),
        key=lambda item: item[1],
        reverse=True,
    )
    p_probs_sorted = sorted(
        pred["priority_probabilities"].items(),
        key=lambda item: item[1],
        reverse=True,
    )

    prediction_id = f"demo_{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(UTC).isoformat()
    word_count = len(enrichment.redacted_text.split())

    return {
        "prediction_id": prediction_id,
        "created_at_utc": created_at,
        "queue": pred["queue"],
        "queue_confidence": pred["queue_confidence"],
        "queue_probabilities": dict(q_probs_sorted),
        "priority": pred["priority"],
        "priority_confidence": pred["priority_confidence"],
        "priority_probabilities": dict(p_probs_sorted),
        "needs_human_review": pred["needs_human_review"],
        "review_reasons": pred["review_reasons"],
        "sla_risk": {
            "risk_score": sla.risk_score,
            "risk_level": sla.risk_level,
            "target_response_hours": sla.target_response_hours,
            "basis": sla.basis,
            "reasons": sla.reasons,
        },
        "pii_detected": enrichment.pii_detected,
        "redacted_text": enrichment.redacted_text,
        "pii_entities": enrichment.pii_entities,
        "sentiment": enrichment.sentiment,
        "sentiment_scores": enrichment.sentiment_scores,
        "key_phrases": enrichment.key_phrases,
        "enrichment_provider": enrichment.provider,
        "queue_model_version": pred["queue_model_version"],
        "priority_model_version": pred["priority_model_version"],
        "model_source": predictor.model_source,
        "text_word_count": word_count,
    }


def to_session_log_record(result: dict[str, Any]) -> dict[str, Any]:
    """Convert an inference outcome into a sanitized, PII-redacted session log record."""
    return {
        "prediction_id": result["prediction_id"],
        "created_at_utc": result["created_at_utc"],
        "queue_pred": result["queue"],
        "queue_confidence": result["queue_confidence"],
        "priority_pred": result["priority"],
        "priority_confidence": result["priority_confidence"],
        "needs_human_review": result["needs_human_review"],
        "sla_risk_level": result["sla_risk"]["risk_level"],
        "sla_risk_score": result["sla_risk"]["risk_score"],
        "pii_detected": result["pii_detected"],
        "redacted_text": result["redacted_text"],
        "text_word_count": result["text_word_count"],
        "queue_model_version": result["queue_model_version"],
        "priority_model_version": result["priority_model_version"],
    }


def process_batch_csv(
    *,
    raw_bytes: bytes,
    predictor: SmartSupportPredictor,
    max_bytes: int = MAX_CSV_BYTES,
    max_rows: int = MAX_CSV_ROWS,
    enrichment_service: TicketEnrichmentService | None = None,
) -> dict[str, Any]:
    """Parse and predict on uploaded CSV bytes with byte/row caps and per-row error capture."""
    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"CSV upload size ({len(raw_bytes):,} bytes) exceeds limit of {max_bytes:,} bytes."
        )

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "body" not in reader.fieldnames:
        raise ValueError("CSV must include a required 'body' header column.")

    valid_inputs: list[tuple[int, str | None, str, float]] = []
    errors: list[dict[str, Any]] = []
    total_rows_seen = 0
    truncated = False

    for row_idx, row in enumerate(reader, start=1):
        total_rows_seen += 1
        if len(valid_inputs) >= max_rows:
            truncated = True
            continue

        subj_raw = row.get("subject")
        body_raw = row.get("body") or ""
        age_raw = (row.get("ticket_age_hours") or "").strip()
        try:
            age_val = float(age_raw) if age_raw else 0.0
        except ValueError:
            errors.append(
                {"row": row_idx, "message": f"Invalid numeric ticket_age_hours: {age_raw!r}."}
            )
            continue

        try:
            clean_subj, clean_body, clean_age = validate_ticket_inputs(
                subj_raw, body_raw, age_val
            )
        except ValueError as exc:
            errors.append({"row": row_idx, "message": str(exc)})
            continue

        valid_inputs.append((row_idx, clean_subj, clean_body, clean_age))

    if not valid_inputs:
        detail = f" ({len(errors)} invalid row(s) found)" if errors else ""
        raise ValueError(f"CSV contained no valid rows with a usable 'body' value{detail}.")

    svc = enrichment_service or TicketEnrichmentService(use_azure=False)
    results: list[dict[str, Any]] = []
    log_records: list[dict[str, Any]] = []

    for row_idx, subj, body, age_val in valid_inputs:
        outcome = analyze_single_ticket(
            predictor=predictor,
            subject=subj,
            body=body,
            ticket_age_hours=age_val,
            enrichment_service=svc,
        )
        results.append(
            {
                "row": row_idx,
                "prediction_id": outcome["prediction_id"],
                "queue": outcome["queue"],
                "queue_confidence": outcome["queue_confidence"],
                "priority": outcome["priority"],
                "priority_confidence": outcome["priority_confidence"],
                "needs_human_review": outcome["needs_human_review"],
                "sla_risk_level": outcome["sla_risk"]["risk_level"],
                "sla_risk_score": outcome["sla_risk"]["risk_score"],
                "pii_detected": outcome["pii_detected"],
                "sentiment": outcome["sentiment"],
                "redacted_text": outcome["redacted_text"],
            }
        )
        log_records.append(to_session_log_record(outcome))

    return {
        "count": len(results),
        "total_rows_seen": total_rows_seen,
        "truncated": truncated,
        "errors": errors,
        "results": results,
        "log_records": log_records,
        "csv_export": dicts_to_csv_text(results),
    }


def dicts_to_csv_text(rows: list[dict[str, Any]]) -> str:
    """Serialize a list of flat dictionaries cleanly into UTF-8 CSV text."""
    if not rows:
        return ""
    buffer = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _read_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_reports_bundle(project_root: Path | None = None) -> dict[str, Any]:
    """Load checked-in evaluation, split, audit, and drift baseline JSON artifacts."""
    root = project_root or get_project_root()
    reports_dir = root / "reports"

    ladder_raw = _read_json_if_exists(reports_dir / "models" / "model_ladder_results.json") or []
    sanitized_ladder = [
        {k: v for k, v in row.items() if k != "artifact_dir"} for row in ladder_raw
    ]

    champions_raw = _read_json_if_exists(reports_dir / "models" / "champions.json") or {}
    sanitized_champions = {
        task: {k: v for k, v in entry.items() if k != "artifact_dir"}
        for task, entry in champions_raw.items()
    }

    split_manifest = _read_json_if_exists(reports_dir / "splits" / "split_manifest.json") or {}
    audit_en = _read_json_if_exists(reports_dir / "audit" / "audit_en.json") or {}
    drift_baseline = _read_json_if_exists(reports_dir / "drift" / "baseline_stats.json") or {}

    return {
        "model_ladder": sanitized_ladder,
        "champions": sanitized_champions,
        "split_manifest": split_manifest,
        "audit_en": audit_en,
        "drift_baseline": drift_baseline,
    }


def validate_and_build_feedback(
    *,
    prediction_record: dict[str, Any] | None,
    corrected_queue: str | None,
    corrected_priority: str | None,
    allowed_queues: list[str],
    allowed_priorities: list[str],
    reviewer_id: str | None = None,
    agent_notes: str | None = None,
) -> dict[str, Any]:
    """Validate agent feedback corrections against official champion class labels."""
    if prediction_record is None:
        raise ValueError("Select a logged demo prediction first before submitting feedback.")

    norm_queue = (corrected_queue or "").strip() or None
    if norm_queue == KEEP_PREDICTED_OPTION:
        norm_queue = None

    norm_priority = (corrected_priority or "").strip() or None
    if norm_priority == KEEP_PREDICTED_OPTION:
        norm_priority = None

    if norm_queue is None and norm_priority is None:
        raise ValueError("Choose at least one of Corrected Queue or Corrected Priority.")

    if norm_queue is not None and norm_queue not in allowed_queues:
        raise ValueError(f"Invalid corrected queue '{norm_queue}'.")
    if norm_priority is not None and norm_priority not in allowed_priorities:
        raise ValueError(f"Invalid corrected priority '{norm_priority}'.")

    clean_reviewer = (reviewer_id or "").strip() or "demo-reviewer"
    clean_notes = (agent_notes or "").strip() or None

    return {
        "feedback_id": f"fb_{uuid.uuid4().hex[:10]}",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "prediction_id": prediction_record["prediction_id"],
        "predicted_queue": prediction_record["queue_pred"],
        "predicted_priority": prediction_record["priority_pred"],
        "corrected_queue": norm_queue or prediction_record["queue_pred"],
        "corrected_priority": norm_priority or prediction_record["priority_pred"],
        "reviewer_id": clean_reviewer,
        "agent_notes": clean_notes or "",
        "redacted_text": prediction_record["redacted_text"],
        "queue_model_version": prediction_record["queue_model_version"],
        "priority_model_version": prediction_record["priority_model_version"],
    }


def compute_session_drift(
    *,
    baseline: dict[str, Any],
    session_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute statistical PSI drift against checked-in validation baseline statistics."""
    if not baseline:
        return {
            "status": "baseline_not_available",
            "sample_count": len(session_logs),
            "message": "Checked-in reports/drift/baseline_stats.json was not found.",
            "metrics": {},
        }
    return compute_drift_report(baseline=baseline, recent_logs=session_logs)
