"""Unit and integration tests for PII redaction, SLA rules, draft adapter, storage, and API."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from smartsupport.api.app import create_app
from smartsupport.config import load_project_env
from smartsupport.modeling.predictor import SmartSupportPredictor, TaskPredictor
from smartsupport.services.draft_adapter import AzureOpenAIDraftAdapter
from smartsupport.services.language_ai import TicketEnrichmentService, redact_pii_local
from smartsupport.services.sla_rules import compute_sla_risk
from smartsupport.storage.database import TicketLogStore


def _dummy_predictor(low_conf: bool = False) -> SmartSupportPredictor:
    q_probs = np.array([[0.45, 0.35, 0.20]] if low_conf else [[0.85, 0.10, 0.05]])
    p_probs = np.array([[0.40, 0.35, 0.25]] if low_conf else [[0.82, 0.12, 0.06]])

    q_pred = TaskPredictor(
        task="queue",
        model_name="tfidf_logreg",
        model_version="1",
        mlflow_run_id="run-q-1",
        labels=["Technical Support", "Billing and Payments", "IT Support"],
        _predict_fn=lambda texts: np.repeat(q_probs, len(texts), axis=0),
    )
    p_pred = TaskPredictor(
        task="priority",
        model_name="distilbert_onnx",
        model_version="2",
        mlflow_run_id="run-p-2",
        labels=["high", "medium", "low"],
        _predict_fn=lambda texts: np.repeat(p_probs, len(texts), axis=0),
    )
    return SmartSupportPredictor(
        queue_predictor=q_pred,
        priority_predictor=p_pred,
        confidence_threshold=0.60,
    )


def test_pii_redaction_and_azure_mock_fallback() -> None:
    text = "Reach Alice at alice.smith@example.com or +1-555-234-5678 from 10.0.1.55 <acc_num>."
    res = redact_pii_local(text)
    assert res.pii_detected is True
    assert "alice.smith@example.com" not in res.redacted_text
    assert "555-234-5678" not in res.redacted_text
    assert "10.0.1.55" not in res.redacted_text
    assert "[REDACTED_EMAIL]" in res.redacted_text

    # Verify Azure client path works when mocked and falls back cleanly on exception.
    svc = TicketEnrichmentService(
        azure_endpoint="https://mock.cognitiveservices.azure.com",
        azure_key="fake-key",
        use_azure=True,
    )
    mock_client = MagicMock()
    mock_client.recognize_pii_entities.side_effect = RuntimeError("Network unavailable")
    svc._build_azure_client = lambda: mock_client  # type: ignore[method-assign]
    enriched = svc.enrich(text)
    assert enriched.provider == "local_fallback"
    assert enriched.pii_detected is True
    assert "alice.smith@example.com" not in enriched.redacted_text


def test_sla_rules_and_disabled_openai_adapter() -> None:
    sla = compute_sla_risk(
        priority="high",
        queue="Service Outages and Maintenance",
        ticket_age_hours=3.0,
        sentiment="negative",
    )
    assert sla.basis == "rule_based_transparent"
    assert sla.risk_level == "high"
    assert sla.target_response_hours == 4
    assert sla.risk_score >= 0.70

    adapter = AzureOpenAIDraftAdapter()
    draft = adapter.generate_draft(
        redacted_text="VPN is down", queue="Technical Support", priority="high"
    )
    assert draft.enabled is False
    assert draft.status == "disabled_by_default"
    assert draft.draft_reply is None


def test_load_project_env_respects_existing_env(tmp_path: Path, monkeypatch: object) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "SMARTSUPPORT_QUEUE_CONF_THRESHOLD=0.77\nSMARTSUPPORT_TEST_KEY=from-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SMARTSUPPORT_QUEUE_CONF_THRESHOLD", "0.91")  # type: ignore[attr-defined]
    monkeypatch.delenv("SMARTSUPPORT_TEST_KEY", raising=False)  # type: ignore[attr-defined]

    loaded = load_project_env(env_file)
    assert loaded == env_file

    import os

    assert os.environ["SMARTSUPPORT_QUEUE_CONF_THRESHOLD"] == "0.91"
    assert os.environ["SMARTSUPPORT_TEST_KEY"] == "from-dotenv"


def test_api_predict_pii_logging_feedback_and_auth(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.delenv("SMARTSUPPORT_API_KEY", raising=False)  # type: ignore[attr-defined]
    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    app = create_app(predictor=_dummy_predictor(low_conf=True), store=store)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/model-info").status_code == 200

    res = client.post(
        "/predict",
        json={
            "subject": "Urgent outage",
            "body": "Server crashed! Contact bob@corp.com or 555-333-4444 immediately.",
            "ticket_age_hours": 2.0,
            "include_draft_reply": True,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["pii_detected"] is True
    assert "bob@corp.com" not in body["redacted_text"]
    assert body["needs_human_review"] is True
    assert body["sla_risk"]["basis"] == "rule_based_transparent"
    assert body["draft_reply_status"]["enabled"] is False
    assert body["queue_model_version"] == "tfidf_logreg:v1"

    # Stored prediction log must contain ONLY redacted text.
    logs = store.fetch_recent_predictions()
    assert len(logs) == 1
    assert "bob@corp.com" not in logs[0]["redacted_text"]

    # Agent feedback capture linked to prediction_id.
    fb = client.post(
        "/feedback",
        json={
            "prediction_id": body["prediction_id"],
            "corrected_queue": "Service Outages and Maintenance",
            "corrected_priority": "high",
            "agent_notes": "Escalated outage ticket.",
        },
    )
    assert fb.status_code == 200
    exported = client.get("/feedback/export").json()
    assert exported["count"] == 1
    assert exported["records"][0]["corrected_queue"] == "Service Outages and Maintenance"
    assert "bob@corp.com" not in exported["records"][0]["redacted_text"]

    # Verify optional API key enforcement when SMARTSUPPORT_API_KEY is configured.
    monkeypatch.setenv("SMARTSUPPORT_API_KEY", "secret-token")  # type: ignore[attr-defined]
    unauth = client.post("/predict", json={"body": "VPN issue please help"})
    assert unauth.status_code == 401
    auth = client.post(
        "/predict",
        headers={"X-API-Key": "secret-token"},
        json={"body": "VPN issue please help"},
    )
    assert auth.status_code == 200


def test_create_app_degrades_gracefully_when_artifacts_missing(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.delenv("SMARTSUPPORT_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "smartsupport.modeling.predictor.get_project_root", lambda: tmp_path
    )
    fake_champ = tmp_path / "champions.json"
    fake_champ.write_text(
        '{"queue": {"model_name": "tfidf_linear_svm", "artifact_dir": "nonexistent/q"}, '
        '"priority": {"model_name": "tfidf_linear_svm", "artifact_dir": "nonexistent/p"}}',
        encoding="utf-8",
    )
    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'degraded.db').as_posix()}")
    app = create_app(store=store, champions_path=fake_champ)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["models_loaded"] is False
    assert client.post("/predict", json={"body": "VPN issue please help"}).status_code == 503
