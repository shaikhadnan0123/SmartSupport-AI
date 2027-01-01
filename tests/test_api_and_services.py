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
    q_probs = np.array(
        [[0.45, 0.35, 0.20, 0.00]] if low_conf else [[0.85, 0.10, 0.05, 0.00]]
    )
    p_probs = np.array([[0.40, 0.35, 0.25]] if low_conf else [[0.82, 0.12, 0.06]])

    q_pred = TaskPredictor(
        task="queue",
        model_name="tfidf_logreg",
        model_version="1",
        mlflow_run_id="run-q-1",
        labels=[
            "Technical Support",
            "Billing and Payments",
            "IT Support",
            "Service Outages and Maintenance",
        ],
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
    assert client.get("/ready").status_code == 200
    assert client.get("/ready").json()["models_loaded"] is True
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
    assert health.json() == {"status": "ok"}

    ready = client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["error"]["code"] == "models_not_ready"

    missing_pred = client.post("/predict", json={"body": "VPN issue please help"})
    assert missing_pred.status_code == 503
    assert missing_pred.json()["error"]["code"] == "service_unavailable"


def test_create_app_loads_from_hf_repo_env_config(
    tmp_path: Path, monkeypatch: object
) -> None:
    import json

    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from smartsupport.data.download import compute_sha256

    bundle_dir = tmp_path / "hf_bundle"
    (bundle_dir / "queue").mkdir(parents=True)
    (bundle_dir / "priority").mkdir(parents=True)

    q_pipe = Pipeline([("v", TfidfVectorizer()), ("c", LogisticRegression())]).fit(
        ["vpn error", "invoice charge"], ["Technical Support", "Billing and Payments"]
    )
    p_pipe = Pipeline([("v", TfidfVectorizer()), ("c", LogisticRegression())]).fit(
        ["urgent crash", "manual question"], ["high", "low"]
    )
    q_file = bundle_dir / "queue" / "model.joblib"
    p_file = bundle_dir / "priority" / "model.joblib"
    joblib.dump(q_pipe, q_file)
    joblib.dump(p_pipe, p_file)

    manifest = {
        "queue": {
            "task": "queue",
            "model_name": "tfidf_linear_svm",
            "model_version": "7",
            "run_id": "r-q",
            "artifact_path": "queue/model.joblib",
            "sha256": compute_sha256(q_file),
        },
        "priority": {
            "task": "priority",
            "model_name": "tfidf_linear_svm",
            "model_version": "7",
            "run_id": "r-p",
            "artifact_path": "priority/model.joblib",
            "sha256": compute_sha256(p_file),
        },
    }
    (bundle_dir / "champions.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.delenv("SMARTSUPPORT_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.setenv(  # type: ignore[attr-defined]
        "SMARTSUPPORT_MODEL_REPO", "shaikhadnan0123/smartsupport-models"
    )
    monkeypatch.setenv("SMARTSUPPORT_MODEL_REVISION", "rev-sha-123")  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: str(bundle_dir / str(kwargs["filename"])),
    )

    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'hf.db').as_posix()}")
    app = create_app(store=store)
    client = TestClient(app)

    info = client.get("/model-info").json()
    expected_src = "hf:shaikhadnan0123/smartsupport-models@rev-sha-123"
    assert info["active_champions"]["model_source"] == expected_src
    pred = client.post("/predict", json={"body": "cannot connect to vpn network"})
    assert pred.status_code == 200
    assert pred.json()["queue"] in {"Technical Support", "Billing and Payments"}


def test_admin_auth_and_metrics_strip_ticket_text(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.delenv("SMARTSUPPORT_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.setenv("SMARTSUPPORT_ADMIN_KEY", "admin-secret")  # type: ignore[attr-defined]

    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'admin.db').as_posix()}")
    app = create_app(predictor=_dummy_predictor(), store=store)
    client = TestClient(app)

    # Public demo endpoints stay open when only SMARTSUPPORT_ADMIN_KEY is configured.
    pred = client.post(
        "/predict",
        json={"body": "Reach alice@example.com for persistent VPN outage help"},
    )
    assert pred.status_code == 200
    pred_id = pred.json()["prediction_id"]

    fb = client.post(
        "/feedback",
        json={
            "prediction_id": pred_id,
            "corrected_queue": "Service Outages and Maintenance",
        },
    )
    assert fb.status_code == 200

    # Protected operational endpoints reject missing or wrong key with structured 401.
    for path in ("/metrics/summary", "/model-info", "/feedback/export"):
        denied = client.get(path)
        assert denied.status_code == 401
        assert denied.json()["error"]["code"] == "unauthorized"

        wrong = client.get(path, headers={"X-API-Key": "wrong-key"})
        assert wrong.status_code == 401

    headers = {"X-API-Key": "admin-secret"}
    assert client.get("/model-info", headers=headers).status_code == 200
    export_resp = client.get("/feedback/export", headers=headers)
    assert export_resp.status_code == 200
    assert export_resp.json()["count"] == 1

    metrics_resp = client.get("/metrics/summary", headers=headers)
    assert metrics_resp.status_code == 200
    metrics_payload = metrics_resp.json()
    assert "stats" in metrics_payload
    assert "drift" in metrics_payload
    assert "recent_predictions" not in metrics_payload
    assert "redacted_text" not in metrics_resp.text
    assert "alice@example.com" not in metrics_resp.text

    # When both keys exist, SMARTSUPPORT_API_KEY must NOT grant admin access.
    monkeypatch.setenv("SMARTSUPPORT_API_KEY", "client-secret")  # type: ignore[attr-defined]
    assert (
        client.get("/metrics/summary", headers={"X-API-Key": "client-secret"}).status_code
        == 401
    )
    assert client.get("/metrics/summary", headers=headers).status_code == 200

    # Fallback to SMARTSUPPORT_API_KEY happens only when SMARTSUPPORT_ADMIN_KEY is unset.
    monkeypatch.delenv("SMARTSUPPORT_ADMIN_KEY", raising=False)  # type: ignore[attr-defined]
    assert client.get("/metrics/summary").status_code == 401
    assert (
        client.get("/metrics/summary", headers={"X-API-Key": "client-secret"}).status_code
        == 200
    )


def test_feedback_validation_and_structured_errors(
    tmp_path: Path, monkeypatch: object
) -> None:
    monkeypatch.delenv("SMARTSUPPORT_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("SMARTSUPPORT_ADMIN_KEY", raising=False)  # type: ignore[attr-defined]

    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'fb_val.db').as_posix()}")
    app = create_app(predictor=_dummy_predictor(), store=store)
    client = TestClient(app)

    pred = client.post("/predict", json={"body": "Email client crashes on attachment preview"})
    assert pred.status_code == 200
    pid = pred.json()["prediction_id"]

    bad_queue = client.post(
        "/feedback",
        json={"prediction_id": pid, "corrected_queue": "Nonexistent Team"},
    )
    assert bad_queue.status_code == 422
    assert bad_queue.json()["error"]["code"] == "invalid_feedback_label"
    assert bad_queue.json()["error"]["details"]["invalid_fields"][0]["field"] == "corrected_queue"

    bad_priority = client.post(
        "/feedback",
        json={"prediction_id": pid, "corrected_priority": "critical"},
    )
    assert bad_priority.status_code == 422
    assert bad_priority.json()["error"]["code"] == "invalid_feedback_label"

    empty_fb = client.post("/feedback", json={"prediction_id": pid})
    assert empty_fb.status_code == 400
    assert empty_fb.json()["error"]["code"] == "empty_feedback"

    missing_pred = client.post(
        "/feedback",
        json={"prediction_id": "pred_does_not_exist", "corrected_priority": "high"},
    )
    assert missing_pred.status_code == 404
    assert missing_pred.json()["error"]["code"] == "prediction_not_found"

    bad_req = client.post("/predict", json={"body": "hi"})
    assert bad_req.status_code == 422
    assert bad_req.json()["error"]["code"] == "validation_error"
    assert isinstance(bad_req.json()["error"]["details"], list)


def test_csv_upload_limits_and_per_row_errors(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.delenv("SMARTSUPPORT_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("SMARTSUPPORT_ADMIN_KEY", raising=False)  # type: ignore[attr-defined]

    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'csv.db').as_posix()}")
    app = create_app(predictor=_dummy_predictor(), store=store)
    client = TestClient(app)

    # Missing required 'body' header returns structured 400.
    bad_header = client.post(
        "/predict/csv",
        files={"file": ("tickets.csv", b"subject,ticket_age_hours\nVPN issue,2\n", "text/csv")},
    )
    assert bad_header.status_code == 400
    assert bad_header.json()["error"]["code"] == "invalid_csv_header"

    # Byte limit enforcement returns structured 413.
    monkeypatch.setenv("SMARTSUPPORT_CSV_MAX_BYTES", "120")  # type: ignore[attr-defined]
    oversize_csv = ("subject,body\n" + ("VPN,Cannot reach corporate gateway\n" * 6)).encode(
        "utf-8"
    )
    too_large = client.post(
        "/predict/csv",
        files={"file": ("big.csv", oversize_csv, "text/csv")},
    )
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "csv_too_large"

    # Row limit enforcement populates truncated and total_rows_seen cleanly.
    monkeypatch.setenv("SMARTSUPPORT_CSV_MAX_BYTES", "524288")  # type: ignore[attr-defined]
    monkeypatch.setenv("SMARTSUPPORT_CSV_MAX_ROWS", "3")  # type: ignore[attr-defined]
    five_rows = (
        "subject,body,ticket_age_hours\n"
        + "\n".join(f"Issue {i},Corporate VPN tunnel fails on login #{i},2" for i in range(5))
        + "\n"
    ).encode("utf-8")
    trunc_resp = client.post(
        "/predict/csv",
        files={"file": ("five.csv", five_rows, "text/csv")},
    )
    assert trunc_resp.status_code == 200
    trunc_data = trunc_resp.json()
    assert trunc_data["count"] == 3
    assert len(trunc_data["predictions"]) == 3
    assert trunc_data["truncated"] is True
    assert trunc_data["total_rows_seen"] == 5
    assert trunc_data["errors"] == []

    # Mixed valid and malformed rows return per-row errors instead of crashing 500.
    monkeypatch.setenv("SMARTSUPPORT_CSV_MAX_ROWS", "50")  # type: ignore[attr-defined]
    mixed_csv = (
        b"subject,body,ticket_age_hours\n"
        b"VPN,Corporate laptop cannot authenticate to VPN,2\n"
        b"BadAge,Valid body text exceeds minimum length,not_a_number\n"
        b"Short,hi,1\n"
        b"Billing,Invoice double charged on monthly plan,4\n"
    )
    mixed_resp = client.post(
        "/predict/csv",
        files={"file": ("mixed.csv", mixed_csv, "text/csv")},
    )
    assert mixed_resp.status_code == 200
    mixed_data = mixed_resp.json()
    assert mixed_data["count"] == 2
    assert mixed_data["truncated"] is False
    assert mixed_data["total_rows_seen"] == 4
    assert [err["row"] for err in mixed_data["errors"]] == [2, 3]


def test_explicit_cors_origins_disables_wildcard(tmp_path: Path, monkeypatch: object) -> None:
    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'cors.db').as_posix()}")

    monkeypatch.delenv("SMARTSUPPORT_CORS_ORIGINS", raising=False)  # type: ignore[attr-defined]
    default_client = TestClient(create_app(predictor=_dummy_predictor(), store=store))
    allowed = default_client.get("/health", headers={"Origin": "http://localhost:8000"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8000"
    blocked = default_client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in blocked.headers

    monkeypatch.setenv("SMARTSUPPORT_CORS_ORIGINS", "*")  # type: ignore[attr-defined]
    wildcard_client = TestClient(create_app(predictor=_dummy_predictor(), store=store))
    no_wild = wildcard_client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in no_wild.headers

    monkeypatch.setenv(  # type: ignore[attr-defined]
        "SMARTSUPPORT_CORS_ORIGINS", "https://demo.example.com"
    )
    custom_client = TestClient(create_app(predictor=_dummy_predictor(), store=store))
    custom_ok = custom_client.get("/health", headers={"Origin": "https://demo.example.com"})
    assert custom_ok.headers.get("access-control-allow-origin") == "https://demo.example.com"


def test_rate_limiting_applies_to_public_routes(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.delenv("SMARTSUPPORT_API_KEY", raising=False)  # type: ignore[attr-defined]
    monkeypatch.delenv("SMARTSUPPORT_ADMIN_KEY", raising=False)  # type: ignore[attr-defined]

    store = TicketLogStore(database_url=f"sqlite:///{(tmp_path / 'rl.db').as_posix()}")
    app = create_app(predictor=_dummy_predictor(), store=store)
    limiter = app.state.limiter
    orig_check = limiter.check
    calls: list[str] = []

    def tracked_check(key: str) -> None:
        calls.append(key)
        if len(calls) > 4:
            from fastapi import HTTPException

            raise HTTPException(status_code=429, detail="Rate limit exceeded in test.")
        orig_check(key)

    limiter.check = tracked_check
    client = TestClient(app)

    r1 = client.post("/predict", json={"body": "Corporate VPN gateway fails to connect"})
    assert r1.status_code == 200
    r2 = client.post(
        "/predict/batch",
        json={"tickets": [{"body": "Corporate VPN gateway fails to connect"}]},
    )
    assert r2.status_code == 200
    r3 = client.post(
        "/predict/csv",
        files={"file": ("t.csv", b"body\nCorporate VPN gateway fails to connect\n", "text/csv")},
    )
    assert r3.status_code == 200
    r4 = client.post(
        "/feedback",
        json={
            "prediction_id": r1.json()["prediction_id"],
            "corrected_priority": "high",
        },
    )
    assert r4.status_code == 200
    assert len(calls) == 4

    r5 = client.post(
        "/feedback",
        json={"prediction_id": r1.json()["prediction_id"], "corrected_priority": "high"},
    )
    assert r5.status_code == 429
    assert r5.json()["error"]["code"] == "rate_limit_exceeded"


def test_dashboard_html_escapes_dynamic_values() -> None:
    from smartsupport.api.dashboard import DASHBOARD_HTML

    assert "function escapeHtml(" in DASHBOARD_HTML
    assert "${data.redacted_text}" not in DASHBOARD_HTML
    assert "${errJson}" not in DASHBOARD_HTML
    assert "${fbJson}" not in DASHBOARD_HTML
    assert "escapeHtml(data.queue)" in DASHBOARD_HTML
    assert "fetch('/ready')" in DASHBOARD_HTML
