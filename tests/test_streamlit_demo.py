"""Tests for the Streamlit Community Cloud demo helpers, packaging, and safety checks."""

from __future__ import annotations

import ast
import csv
import importlib
import io
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from smartsupport.data.download import compute_sha256
from smartsupport.demo import (
    DEFAULT_HF_MODEL_REPO,
    DEFAULT_HF_MODEL_REVISION,
    DEMO_PII_BANNER,
    MAX_CSV_BYTES,
    analyze_single_ticket,
    load_demo_predictor,
    load_reports_bundle,
    process_batch_csv,
    to_session_log_record,
    validate_and_build_feedback,
)
from smartsupport.modeling.predictor import SmartSupportPredictor, TaskPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_joblib_bundle(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Build a valid local portable bundle with matching SHA-256 checksums."""
    bundle_dir = tmp_path / "hf-model"
    (bundle_dir / "queue").mkdir(parents=True)
    (bundle_dir / "priority").mkdir(parents=True)

    q_texts = [
        "vpn authentication network failure laptop",
        "invoice duplicate billing statement refund",
        "outage down gateway unavailable urgent",
    ]
    q_labels = ["Technical Support", "Billing and Payments", "Service Outages and Maintenance"]
    q_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", DummyClassifier(strategy="uniform", random_state=42)),
        ]
    )
    q_pipe.fit(q_texts, q_labels)
    q_file = bundle_dir / "queue" / "model.joblib"
    joblib.dump(q_pipe, q_file)

    p_texts = ["urgent outage down", "minor billing question", "standard request help"]
    p_labels = ["high", "low", "medium"]
    p_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", DummyClassifier(strategy="uniform", random_state=42)),
        ]
    )
    p_pipe.fit(p_texts, p_labels)
    p_file = bundle_dir / "priority" / "model.joblib"
    joblib.dump(p_pipe, p_file)

    q_sha = compute_sha256(q_file)
    p_sha = compute_sha256(p_file)
    manifest = {
        "bundle_format_version": "1.0",
        "confidence_thresholds": {"queue": 0.45, "priority": 0.52},
        "queue": {
            "task": "queue",
            "model_name": "tfidf_linear_svm",
            "model_version": "7",
            "run_id": "run-q-7",
            "artifact_path": "queue/model.joblib",
            "sha256": q_sha,
        },
        "priority": {
            "task": "priority",
            "model_name": "tfidf_linear_svm",
            "model_version": "7",
            "run_id": "run-p-7",
            "artifact_path": "priority/model.joblib",
            "sha256": p_sha,
        },
    }
    manifest_file = bundle_dir / "champions.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir, {"queue": q_sha, "priority": p_sha}


def _dummy_predictor(low_conf: bool = False) -> SmartSupportPredictor:
    q_probs = np.array(
        [[0.40, 0.35, 0.25]] if low_conf else [[0.85, 0.10, 0.05]]
    )
    p_probs = np.array([[0.42, 0.33, 0.25]] if low_conf else [[0.82, 0.10, 0.08]])
    return SmartSupportPredictor(
        queue_predictor=TaskPredictor(
            task="queue",
            model_name="tfidf_linear_svm",
            model_version="7",
            mlflow_run_id="run-q-7",
            labels=["Technical Support", "Billing and Payments", "Service Outages and Maintenance"],
            _predict_fn=lambda texts: np.repeat(q_probs, len(texts), axis=0),
        ),
        priority_predictor=TaskPredictor(
            task="priority",
            model_name="tfidf_linear_svm",
            model_version="7",
            mlflow_run_id="run-p-7",
            labels=["high", "low", "medium"],
            _predict_fn=lambda texts: np.repeat(p_probs, len(texts), axis=0),
        ),
        queue_confidence_threshold=0.45,
        priority_confidence_threshold=0.52,
        model_source=f"hf:{DEFAULT_HF_MODEL_REPO}@{DEFAULT_HF_MODEL_REVISION}",
    )


def test_load_demo_predictor_uses_pinned_hf_defaults_and_verifies_sha(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, _ = _make_joblib_bundle(tmp_path)
    monkeypatch.delenv("SMARTSUPPORT_MODEL_REPO", raising=False)
    monkeypatch.delenv("SMARTSUPPORT_MODEL_REVISION", raising=False)
    monkeypatch.delenv("SMARTSUPPORT_USE_LOCAL_BUNDLE", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    download_calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        download_calls.append(dict(kwargs))
        return str(bundle_dir / str(kwargs["filename"]))

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)

    loaded = load_demo_predictor(
        local_manifest_path=tmp_path / "missing" / "champions.json",
        project_root=tmp_path,
    )
    assert loaded.source_mode == "huggingface_hub"
    assert loaded.repo_id == DEFAULT_HF_MODEL_REPO
    assert loaded.revision == DEFAULT_HF_MODEL_REVISION
    assert loaded.model_source == f"hf:{DEFAULT_HF_MODEL_REPO}@{DEFAULT_HF_MODEL_REVISION}"
    assert [c["filename"] for c in download_calls] == [
        "champions.json",
        "queue/model.joblib",
        "priority/model.joblib",
    ]
    assert all(c.get("revision") == DEFAULT_HF_MODEL_REVISION for c in download_calls)
    assert all("token" not in c for c in download_calls)


def test_load_demo_predictor_checksum_mismatch_never_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, _ = _make_joblib_bundle(tmp_path)
    # Create an uncorrupted offline fallback bundle in a separate folder to ensure it is NOT used.
    fallback_dir, _ = _make_joblib_bundle(tmp_path / "fallback")
    fallback_manifest = fallback_dir / "champions.json"

    # Corrupt SHA-256 in the HF Hub manifest.
    tampered = json.loads((bundle_dir / "champions.json").read_text(encoding="utf-8"))
    tampered["queue"]["sha256"] = "0" * 64
    (bundle_dir / "champions.json").write_text(json.dumps(tampered), encoding="utf-8")

    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: str(bundle_dir / str(kwargs["filename"])),
    )

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_demo_predictor(
            local_manifest_path=fallback_manifest,
            project_root=tmp_path,
        )


def test_load_demo_predictor_falls_back_to_local_bundle_when_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, _ = _make_joblib_bundle(tmp_path)
    monkeypatch.delenv("SMARTSUPPORT_USE_LOCAL_BUNDLE", raising=False)

    def raise_offline(**_kwargs: object) -> str:
        raise OSError("Network offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", raise_offline)

    loaded = load_demo_predictor(
        local_manifest_path=bundle_dir / "champions.json",
        project_root=tmp_path,
    )
    assert loaded.source_mode == "local_fallback"
    assert loaded.fallback_reason == "Network offline"
    assert loaded.predictor.queue_predictor.model_name == "tfidf_linear_svm"


def test_analyze_single_ticket_redacts_pii_and_applies_sla_rules() -> None:
    res = analyze_single_ticket(
        predictor=_dummy_predictor(low_conf=True),
        subject="<script>alert(1)</script> VPN down",
        body="Reach alice@example.com on +1-555-234-5678, account 123456789012 offline.",
        ticket_age_hours=4.0,
    )
    assert res["pii_detected"] is True
    assert "alice@example.com" not in res["redacted_text"]
    assert "555-234-5678" not in res["redacted_text"]
    assert "123456789012" not in res["redacted_text"]
    assert "[REDACTED_EMAIL]" in res["redacted_text"]
    assert "[REDACTED_" in res["redacted_text"]
    assert res["needs_human_review"] is True
    assert res["sla_risk"]["basis"] == "rule_based_transparent"
    assert res["queue_model_version"] == "tfidf_linear_svm:v7"

    log_rec = to_session_log_record(res)
    assert "alice@example.com" not in log_rec["redacted_text"]


def test_process_batch_csv_limits_per_row_errors_and_redacted_export() -> None:
    pred = _dummy_predictor()

    with pytest.raises(ValueError, match="required 'body' header"):
        process_batch_csv(
            raw_bytes=b"subject,ticket_age_hours\nVPN down,2\n",
            predictor=pred,
        )

    with pytest.raises(ValueError, match="exceeds limit"):
        process_batch_csv(
            raw_bytes=b"a" * (MAX_CSV_BYTES + 1),
            predictor=pred,
        )

    mixed = (
        b"subject,body,ticket_age_hours\n"
        b"VPN,Contact alice@example.com because VPN fails,2\n"
        b"BadAge,Valid body content for ticket triage,not_a_number\n"
        b"TooShort,hi,1\n"
        b"Billing,Duplicate charge on invoice INV-42,3\n"
        b"Extra,Corporate laptop cannot connect to Wi-Fi,1\n"
    )
    out = process_batch_csv(raw_bytes=mixed, predictor=pred, max_rows=2)
    assert out["count"] == 2
    assert out["total_rows_seen"] == 5
    assert out["truncated"] is True
    assert [e["row"] for e in out["errors"]] == [2, 3]
    assert "alice@example.com" not in out["csv_export"]
    assert "[REDACTED_EMAIL]" in out["csv_export"]


def test_reports_bundle_and_feedback_validation() -> None:
    reports = load_reports_bundle(project_root=REPO_ROOT)
    assert reports["split_manifest"]["total_locked_rows"] == 16338
    assert reports["champions"]["queue"]["model_name"] == "tfidf_linear_svm"
    assert len(reports["model_ladder"]) == 10
    assert all("artifact_dir" not in row for row in reports["model_ladder"])

    pred_out = analyze_single_ticket(
        predictor=_dummy_predictor(),
        subject="Billing error",
        body="Duplicate invoice statement for enterprise seat plan",
        ticket_age_hours=2.0,
    )
    rec = to_session_log_record(pred_out)

    with pytest.raises(ValueError, match="Choose at least one"):
        validate_and_build_feedback(
            prediction_record=rec,
            corrected_queue="-- keep predicted --",
            corrected_priority="-- keep predicted --",
            allowed_queues=["Technical Support"],
            allowed_priorities=["high", "low", "medium"],
        )

    with pytest.raises(ValueError, match="Invalid corrected queue"):
        validate_and_build_feedback(
            prediction_record=rec,
            corrected_queue="Fake Queue",
            corrected_priority=None,
            allowed_queues=["Technical Support", "Billing and Payments"],
            allowed_priorities=["high", "low", "medium"],
        )

    fb = validate_and_build_feedback(
        prediction_record=rec,
        corrected_queue="Billing and Payments",
        corrected_priority="high",
        allowed_queues=["Technical Support", "Billing and Payments"],
        allowed_priorities=["high", "low", "medium"],
        agent_notes="Verified billing escalation.",
    )
    assert fb["corrected_queue"] == "Billing and Payments"
    assert fb["corrected_priority"] == "high"

    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=list(fb.keys()))
    writer.writeheader()
    writer.writerow(fb)
    assert "Billing and Payments" in csv_buf.getvalue()


def test_streamlit_packaging_and_safety_invariants() -> None:
    req_lines = [
        line.strip().lower()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    req_body = "\n".join(req_lines)
    for banned in (
        "torch",
        "transformers",
        "sentence-transformers",
        "onnxruntime",
        "mlflow",
        "azure-",
        "datasets",
    ):
        assert banned not in req_body

    assert "scikit-learn==" in req_body
    assert "joblib==" in req_body

    app_path = REPO_ROOT / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(app_path))

    assert "unsafe_allow_html" not in source
    assert "hf_" not in source
    assert "@st.cache_resource" in source
    assert "@st.cache_data" in source
    assert DEMO_PII_BANNER == "Portfolio demo — do not enter real customer PII."
    assert "DEMO_PII_BANNER" in source


def test_streamlit_app_imports_cleanly_with_mocked_streamlit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify streamlit_app.py imports and executes main() without error when mocked."""
    fake_st = types.ModuleType("streamlit")
    fake_st.session_state = {}
    fake_st.secrets = {}
    fake_st.cache_resource = lambda *_a, **_kw: (lambda fn: fn)
    fake_st.cache_data = lambda *_a, **_kw: (lambda fn: fn)

    class _Ctx:
        def __enter__(self) -> _Ctx:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

        def metric(self, *_a: object, **_kw: object) -> None:
            return None

    for name in (
        "set_page_config",
        "title",
        "caption",
        "warning",
        "info",
        "error",
        "success",
        "subheader",
        "write",
        "text",
        "code",
        "json",
        "dataframe",
        "bar_chart",
        "download_button",
        "button",
        "stop",
    ):
        setattr(fake_st, name, MagicMock())

    fake_st.columns = lambda n: [_Ctx() for _ in range(n)]
    fake_st.tabs = MagicMock(side_effect=lambda names: [_Ctx() for _ in names])
    fake_st.form = lambda *_a, **_kw: _Ctx()
    fake_st.form_submit_button = lambda *_a, **_kw: False
    fake_st.selectbox = lambda _label, options, **_kw: options[0]
    fake_st.text_input = lambda *_a, value="", **_kw: value
    fake_st.text_area = lambda *_a, value="", **_kw: value
    fake_st.number_input = lambda *_a, value=0.0, **_kw: value
    fake_st.file_uploader = lambda *_a, **_kw: None

    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    bundle_dir, _ = _make_joblib_bundle(tmp_path)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: str(bundle_dir / str(kwargs["filename"])),
    )

    if "streamlit_app" in sys.modules:
        del sys.modules["streamlit_app"]
    mod = importlib.import_module("streamlit_app")
    mod.main()

    fake_st.warning.assert_any_call(DEMO_PII_BANNER)
    assert fake_st.tabs.call_args is not None


def test_config_and_demo_import_when_dotenv_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure smartsupport.config and smartsupport.demo import if python-dotenv is missing."""
    import builtins

    import smartsupport

    real_import = builtins.__import__
    orig_config = sys.modules.get("smartsupport.config")
    orig_demo = sys.modules.get("smartsupport.demo")

    def block_dotenv(
        name: str,
        globals_dict: dict[str, Any] | None = None,
        locals_dict: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "dotenv" or name.startswith("dotenv."):
            raise ImportError("Simulated missing python-dotenv")
        return real_import(name, globals_dict, locals_dict, fromlist, level)

    monkeypatch.delitem(sys.modules, "dotenv", raising=False)
    monkeypatch.delitem(sys.modules, "smartsupport.config", raising=False)
    monkeypatch.delitem(sys.modules, "smartsupport.demo", raising=False)
    monkeypatch.setattr(builtins, "__import__", block_dotenv)

    cfg_mod = importlib.import_module("smartsupport.config")
    demo_mod = importlib.import_module("smartsupport.demo")

    assert cfg_mod.load_dotenv(dotenv_path=tmp_path / ".env") is False
    assert cfg_mod.load_project_env(tmp_path / "missing.env") is None
    assert cfg_mod.get_project_root().is_dir()
    assert hasattr(demo_mod, "load_demo_predictor")

    if orig_config is not None:
        monkeypatch.setattr(smartsupport, "config", orig_config, raising=False)
    if orig_demo is not None:
        monkeypatch.setattr(smartsupport, "demo", orig_demo, raising=False)
