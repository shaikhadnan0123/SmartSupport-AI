"""Public Streamlit Community Cloud demo for SmartSupport AI.

Enterprise production API and persistent storage live in the FastAPI service
(`src/smartsupport/api/app.py`). This app provides an interactive portfolio demo
loading SHA-256-verified TF-IDF champions from a pinned Hugging Face revision,
with offline fallback to `dist/hf-model/` during local development.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartsupport.demo import (  # noqa: E402
    DEFAULT_HF_MODEL_REPO,
    DEFAULT_HF_MODEL_REVISION,
    DEMO_PII_BANNER,
    KEEP_PREDICTED_OPTION,
    MAX_CSV_BYTES,
    MAX_CSV_ROWS,
    LoadedDemoBundle,
    analyze_single_ticket,
    compute_session_drift,
    dicts_to_csv_text,
    load_demo_predictor,
    load_reports_bundle,
    process_batch_csv,
    to_session_log_record,
    validate_and_build_feedback,
)

SAMPLE_TICKETS: dict[str, dict[str, Any]] = {
    "Custom input": {"subject": "", "body": "", "age": 0.0},
    "VPN Outage + PII Sample": {
        "subject": "VPN authentication failure on corporate laptop",
        "body": (
            "Urgent: Account 123456789012 cannot connect to corporate VPN since 08:00. "
            "Contact alice@example.com or 555-234-5678 from IP 10.0.4.21."
        ),
        "age": 4.5,
    },
    "Billing Overcharge Sample": {
        "subject": "Duplicate monthly subscription invoice",
        "body": (
            "We were double-charged on this month's enterprise billing statement. "
            "Please review invoice INV-9842 and issue a refund."
        ),
        "age": 12.0,
    },
    "Ambiguous Low-Confidence Sample": {
        "subject": "Question",
        "body": "Hello team, please check our recent request when convenient.",
        "age": 1.0,
    },
}

SAMPLE_BATCH_CSV = (
    "subject,body,ticket_age_hours\n"
    "VPN Outage,Corporate users cannot connect to VPN gateway from branch office,3.5\n"
    "Billing Error,Double charge appeared on monthly invoice INV-4402,10.0\n"
    "Password Reset,Locked out of SSO portal after MFA phone replacement,1.5\n"
)


@st.cache_resource(show_spinner="Loading SHA-256-verified SmartSupport champion models...")
def get_cached_model_bundle() -> LoadedDemoBundle:
    """Download champions.json and model.joblib files from pinned HF revision (cached)."""
    secrets_obj: Any = None
    try:
        secrets_obj = st.secrets
    except Exception:
        secrets_obj = None
    return load_demo_predictor(secrets_obj=secrets_obj, project_root=PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def get_cached_reports_bundle() -> dict[str, Any]:
    """Load checked-in evaluation, split, audit, and drift baseline JSON artifacts (cached)."""
    return load_reports_bundle(project_root=PROJECT_ROOT)


def _init_session_state() -> None:
    if "demo_predictions" not in st.session_state:
        st.session_state["demo_predictions"] = []
    if "demo_feedback" not in st.session_state:
        st.session_state["demo_feedback"] = []
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None


def _render_single_prediction_result(res: dict[str, Any]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Queue", res["queue"], f"{res['queue_confidence']:.2%} conf")
    c2.metric("Predicted Priority", res["priority"], f"{res['priority_confidence']:.2%} conf")
    sla = res["sla_risk"]
    c3.metric(
        "Rule-Based SLA Risk",
        sla["risk_level"].upper(),
        f"Score {sla['risk_score']:.2f} ({sla['target_response_hours']}h target)",
    )
    c4.metric(
        "Human Review Gate",
        "REVIEW NEEDED" if res["needs_human_review"] else "AUTO-TRIAGE OK",
        f"PII Flagged: {'Yes' if res['pii_detected'] else 'No'}",
    )

    if res["needs_human_review"]:
        st.warning("Human Review Recommended: " + " | ".join(res["review_reasons"]))
    else:
        st.success("Confidence exceeds calibrated thresholds for both queue and priority.")

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Top Queue Probabilities")
        top_q = list(res["queue_probabilities"].items())[:5]
        q_df = pd.DataFrame(top_q, columns=["Queue", "Probability"]).set_index("Queue")
        st.bar_chart(q_df)
        st.dataframe(q_df.reset_index(), hide_index=True, use_container_width=True)

    with right_col:
        st.subheader("Priority Probabilities & SLA Rules")
        p_df = pd.DataFrame(
            list(res["priority_probabilities"].items()),
            columns=["Priority", "Probability"],
        )
        st.dataframe(p_df, hide_index=True, use_container_width=True)
        st.caption(f"SLA basis: `{sla['basis']}` (rule-based; dataset has zero timestamps).")
        for reason in sla["reasons"]:
            st.write(f"- {reason}")

    st.subheader("PII Redaction & NLP Enrichment")
    st.caption(
        f"Provider: `{res['enrichment_provider']}` | Sentiment: `{res['sentiment']}` | "
        f"Prediction ID: `{res['prediction_id']}`"
    )
    st.text("Redacted ticket text (safe for logging):")
    st.code(res["redacted_text"], language="text")
    if res["key_phrases"]:
        st.caption("Extracted key phrases:")
        st.code(", ".join(res["key_phrases"]), language="text")

    st.caption(
        f"Models: `{res['queue_model_version']}` & `{res['priority_model_version']}` | "
        f"Source: `{res['model_source']}` | Latency: `{res['latency_ms']} ms`"
    )


def _render_live_triage_tab(bundle: LoadedDemoBundle) -> None:
    st.subheader("Live Ticket Triage")
    sample_choice = st.selectbox(
        "Load a sample ticket (optional)",
        options=list(SAMPLE_TICKETS.keys()),
        index=0,
    )
    sample = SAMPLE_TICKETS[sample_choice]

    with st.form("live_triage_form"):
        subject = st.text_input(
            "Subject (optional)",
            value=sample["subject"],
            max_chars=300,
            placeholder="e.g., VPN authentication failure on corporate laptop",
        )
        body = st.text_area(
            "Ticket Body",
            value=sample["body"],
            height=150,
            max_chars=8000,
            placeholder="Describe the support issue (do not enter real customer PII)...",
        )
        ticket_age_hours = st.number_input(
            "Ticket Age (hours, used by rule-based SLA scorer)",
            min_value=0.0,
            max_value=720.0,
            value=float(sample["age"]),
            step=0.5,
        )
        submitted = st.form_submit_button("Analyze Ticket", type="primary")

    if submitted:
        try:
            t0 = time.perf_counter()
            result = analyze_single_ticket(
                predictor=bundle.predictor,
                subject=subject,
                body=body,
                ticket_age_hours=float(ticket_age_hours),
            )
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["last_prediction"] = result
            st.session_state["demo_predictions"].insert(0, to_session_log_record(result))

    if st.session_state["last_prediction"] is not None:
        _render_single_prediction_result(st.session_state["last_prediction"])


def _render_batch_csv_tab(bundle: LoadedDemoBundle) -> None:
    st.subheader("Batch CSV Triage")
    st.caption(
        f"Limits: max `{MAX_CSV_BYTES:,}` bytes (512 KB), max `{MAX_CSV_ROWS}` valid rows per "
        "upload, required `'body'` header column, optional `'subject'` and `'ticket_age_hours'`."
    )
    st.download_button(
        label="Download Sample Batch CSV",
        data=SAMPLE_BATCH_CSV.encode("utf-8"),
        file_name="smartsupport_sample_tickets.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Upload support tickets CSV",
        type=["csv"],
        accept_multiple_files=False,
    )
    if uploaded is None:
        return

    if st.button("Run Batch Triage", type="primary"):
        raw_bytes = uploaded.getvalue()
        try:
            batch_out = process_batch_csv(
                raw_bytes=raw_bytes,
                predictor=bundle.predictor,
                max_bytes=MAX_CSV_BYTES,
                max_rows=MAX_CSV_ROWS,
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        for rec in reversed(batch_out["log_records"]):
            st.session_state["demo_predictions"].insert(0, rec)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Rows", batch_out["count"])
        m2.metric("Total Rows Seen", batch_out["total_rows_seen"])
        m3.metric("Truncated", "Yes" if batch_out["truncated"] else "No")
        m4.metric("Row Errors", len(batch_out["errors"]))

        if batch_out["truncated"]:
            st.warning(
                f"Batch truncated to `{MAX_CSV_ROWS}` rows "
                f"(saw `{batch_out['total_rows_seen']}` rows total)."
            )

        if batch_out["errors"]:
            st.warning("Some CSV rows failed validation and were skipped:")
            st.dataframe(
                pd.DataFrame(batch_out["errors"]),
                hide_index=True,
                use_container_width=True,
            )

        st.dataframe(
            pd.DataFrame(batch_out["results"]),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            label="Download Batch Results CSV (PII-Redacted)",
            data=batch_out["csv_export"].encode("utf-8"),
            file_name="smartsupport_batch_predictions.csv",
            mime="text/csv",
        )


def _render_model_card_tab(bundle: LoadedDemoBundle, reports: dict[str, Any]) -> None:
    st.subheader("Model Card & Benchmark Leaderboard (from checked-in reports JSON)")

    champions = reports.get("champions", {})
    split_manifest = reports.get("split_manifest", {})
    audit_en = reports.get("audit_en", {})
    ladder = reports.get("model_ladder", [])

    provenance = audit_en.get("provenance", {})
    splits = split_manifest.get("splits", {})

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Repo", str(provenance.get("repo_id", "N/A")))
    col2.metric("License", str(provenance.get("license", "N/A")))
    col3.metric(
        "Locked Split Rows",
        split_manifest.get("total_locked_rows", "N/A"),
        f"{split_manifest.get('unique_clusters', 'N/A')} clusters",
    )
    col4.metric(
        "Train / Val / Test",
        f"{splits.get('train', {}).get('rows', 0)} / "
        f"{splits.get('val', {}).get('rows', 0)} / "
        f"{splits.get('test', {}).get('rows', 0)}",
    )

    if champions:
        st.subheader("Promoted Champions Summary")
        champ_rows = []
        for task in ("queue", "priority"):
            entry = champions.get(task)
            if not entry:
                continue
            champ_rows.append(
                {
                    "Task": task,
                    "Model": entry.get("model_name"),
                    "MLflow Version": entry.get("model_version"),
                    "Val Macro-F1": entry.get("val_macro_f1"),
                    "Test Macro-F1": entry.get("test_macro_f1"),
                    "Test Accuracy": entry.get("test_accuracy"),
                    "High-Priority Recall": entry.get("val_high_priority_recall")
                    if task == "priority"
                    else None,
                    "Test Min-Class Recall": entry.get("test_min_class_recall"),
                    "Val p95 Latency (ms)": entry.get("val_latency_p95_ms"),
                    "Model Size (MB)": entry.get("model_size_mb"),
                }
            )
        st.dataframe(pd.DataFrame(champ_rows), hide_index=True, use_container_width=True)

    if ladder:
        st.subheader("5-Model Ladder Comparison")
        ladder_df = pd.DataFrame(ladder)
        st.dataframe(ladder_df, hide_index=True, use_container_width=True)

        chart_df = ladder_df[["task", "model_name", "test_macro_f1"]].copy()
        chart_df["model"] = chart_df["task"] + ": " + chart_df["model_name"]
        st.bar_chart(chart_df.set_index("model")[["test_macro_f1"]])

    st.subheader("Audit Findings & Honest Scope Boundaries")
    recs = audit_en.get("recommendations", {})
    for finding in recs.get("key_findings", []):
        st.write(f"- {finding}")
    for warning in recs.get("risks_and_warnings", []):
        st.write(f"- {warning}")

    if provenance.get("sla_note"):
        st.info(provenance["sla_note"])

    st.caption(
        f"Active HF source: `{bundle.repo_id}` @ `{bundle.revision}` | "
        f"Loaded via `{bundle.source_mode}`"
    )


def _render_operations_feedback_tab(
    bundle: LoadedDemoBundle,
    reports: dict[str, Any],
) -> None:
    st.subheader("Operations Summary & Agent Feedback Capture")
    st.warning(
        "Demo storage is session-scoped and NOT durable across browser refreshes or container "
        "restarts. Enterprise prediction persistence, admin-protected metrics, and "
        "`/feedback/export` run in the FastAPI service (`src/smartsupport/api/app.py`)."
    )

    logs: list[dict[str, Any]] = st.session_state["demo_predictions"]
    feedback_rows: list[dict[str, Any]] = st.session_state["demo_feedback"]

    total_preds = len(logs)
    review_rate = (
        sum(1 for item in logs if item.get("needs_human_review")) / total_preds
        if total_preds
        else 0.0
    )
    pii_count = sum(1 for item in logs if item.get("pii_detected"))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Session Predictions", total_preds)
    m2.metric("Human Review Rate", f"{review_rate:.1%}")
    m3.metric("PII Flagged & Redacted", pii_count)
    m4.metric("Session Corrections", len(feedback_rows))

    st.subheader("Submit Agent Correction")
    if not logs:
        st.info("Run at least one prediction in Live Ticket Triage or Batch CSV to log feedback.")
    else:
        pred_by_id = {item["prediction_id"]: item for item in logs}
        selected_id = st.selectbox(
            "Prediction ID",
            options=list(pred_by_id.keys()),
        )
        selected_rec = pred_by_id[selected_id]
        st.caption(
            f"Predicted Queue: `{selected_rec['queue_pred']}` "
            f"({selected_rec['queue_confidence']:.2f}) | "
            f"Predicted Priority: `{selected_rec['priority_pred']}` "
            f"({selected_rec['priority_confidence']:.2f})"
        )
        st.code(selected_rec["redacted_text"], language="text")

        allowed_queues = list(bundle.predictor.queue_predictor.labels)
        allowed_priorities = list(bundle.predictor.priority_predictor.labels)

        with st.form("feedback_form"):
            corrected_queue = st.selectbox(
                "Corrected Queue",
                options=[KEEP_PREDICTED_OPTION, *allowed_queues],
            )
            corrected_priority = st.selectbox(
                "Corrected Priority",
                options=[KEEP_PREDICTED_OPTION, *allowed_priorities],
            )
            reviewer_id = st.text_input(
                "Reviewer ID (optional)",
                value="demo-reviewer",
                max_chars=80,
            )
            agent_notes = st.text_input(
                "Agent Notes (optional)",
                max_chars=500,
                placeholder="Reason for queue/priority override",
            )
            submit_fb = st.form_submit_button("Save Correction to Session", type="primary")

        if submit_fb:
            try:
                fb_record = validate_and_build_feedback(
                    prediction_record=selected_rec,
                    corrected_queue=corrected_queue,
                    corrected_priority=corrected_priority,
                    allowed_queues=allowed_queues,
                    allowed_priorities=allowed_priorities,
                    reviewer_id=reviewer_id,
                    agent_notes=agent_notes,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["demo_feedback"].insert(0, fb_record)
                st.success(f"Recorded correction `{fb_record['feedback_id']}` for `{selected_id}`.")

    if feedback_rows:
        st.subheader("Session Feedback Log (Ephemeral)")
        st.dataframe(pd.DataFrame(feedback_rows), hide_index=True, use_container_width=True)
        fb_csv = dicts_to_csv_text(feedback_rows)
        st.download_button(
            label="Download Feedback CSV",
            data=fb_csv.encode("utf-8"),
            file_name="smartsupport_demo_feedback.csv",
            mime="text/csv",
        )

    st.subheader("Session Drift Check (PSI vs Checked-in Validation Baseline)")
    drift_report = compute_session_drift(
        baseline=reports.get("drift_baseline", {}),
        session_logs=logs,
    )
    st.json(drift_report)


def main() -> None:
    st.set_page_config(
        page_title="SmartSupport AI — Enterprise Ticket Triage Demo",
        layout="wide",
    )
    _init_session_state()

    st.title("SmartSupport AI — Enterprise Ticket Intelligence Demo")
    st.caption(
        "Free public Streamlit Community Cloud demo backed by SHA-256-verified TF-IDF "
        "champions. FastAPI remains the enterprise production API layer."
    )
    st.warning(DEMO_PII_BANNER)

    try:
        bundle = get_cached_model_bundle()
    except Exception as exc:
        st.error(
            f"Failed to load verified champion models ({DEFAULT_HF_MODEL_REPO} @ "
            f"{DEFAULT_HF_MODEL_REVISION[:12]}): {exc}"
        )
        st.stop()
        return

    reports = get_cached_reports_bundle()

    status_label = (
        f"Loaded from Hugging Face Hub (`{bundle.repo_id}` @ `{bundle.revision[:12]}`)"
        if bundle.source_mode == "huggingface_hub"
        else f"Loaded offline fallback bundle (`{bundle.model_source}`)"
    )
    st.info(status_label)
    if bundle.fallback_reason and bundle.source_mode == "local_fallback":
        st.caption(f"HF Hub unavailable offline ({bundle.fallback_reason}); using local bundle.")

    tab_live, tab_batch, tab_card, tab_ops = st.tabs(
        [
            "1. Live Ticket Triage",
            "2. Batch CSV",
            "3. Model Card & Leaderboard",
            "4. Operations & Feedback",
        ]
    )

    with tab_live:
        _render_live_triage_tab(bundle)
    with tab_batch:
        _render_batch_csv_tab(bundle)
    with tab_card:
        _render_model_card_tab(bundle, reports)
    with tab_ops:
        _render_operations_feedback_tab(bundle, reports)


if __name__ == "__main__":
    main()
