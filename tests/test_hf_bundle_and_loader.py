"""Unit tests for portable HF model bundle export, checksum verification, and loading."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from smartsupport.data.download import compute_sha256
from smartsupport.modeling.export_bundle import export_hf_model_bundle
from smartsupport.modeling.predictor import SmartSupportPredictor, verify_file_sha256


def _build_tiny_pipeline(labels_texts: list[tuple[str, str]]) -> Pipeline:
    texts = [t for _, t in labels_texts]
    labels = [lbl for lbl, _ in labels_texts]
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=200)),
        ]
    )
    pipe.fit(texts, labels)
    return pipe


def _setup_fake_project(tmp_path: Path) -> Path:
    q_dir = tmp_path / "models" / "artifacts" / "queue" / "tfidf_linear_svm"
    p_dir = tmp_path / "models" / "artifacts" / "priority" / "tfidf_linear_svm"
    q_dir.mkdir(parents=True)
    p_dir.mkdir(parents=True)

    q_pipe = _build_tiny_pipeline(
        [
            ("Technical Support", "vpn failure server crash"),
            ("Technical Support", "cannot connect network"),
            ("Billing and Payments", "invoice charge refund"),
            ("Billing and Payments", "payment card billing"),
        ]
    )
    p_pipe = _build_tiny_pipeline(
        [
            ("high", "urgent server outage crash"),
            ("high", "critical production down"),
            ("low", "documentation question manual"),
            ("low", "friendly inquiry thanks"),
        ]
    )
    joblib.dump(q_pipe, q_dir / "model.joblib")
    joblib.dump(p_pipe, p_dir / "model.joblib")

    champions_dir = tmp_path / "reports" / "models"
    champions_dir.mkdir(parents=True)
    champions = {
        "queue": {
            "task": "queue",
            "model_name": "tfidf_linear_svm",
            "model_version": "7",
            "run_id": "run-queue-7",
            "val_accuracy": 0.627,
            "val_macro_f1": 0.6385,
            "test_accuracy": 0.6354,
            "test_macro_f1": 0.6596,
            "test_min_class_recall": 0.4237,
            "val_latency_p95_ms": 38.605,
            "model_size_mb": 10.829,
            "artifact_dir": "C:\\fake\\windows\\path\\should_not_leak",
        },
        "priority": {
            "task": "priority",
            "model_name": "tfidf_linear_svm",
            "model_version": "7",
            "run_id": "run-priority-7",
            "val_accuracy": 0.6617,
            "val_macro_f1": 0.6356,
            "test_accuracy": 0.6461,
            "test_macro_f1": 0.6181,
            "test_high_priority_recall": 0.7233,
            "val_latency_p95_ms": 15.468,
            "model_size_mb": 4.411,
            "artifact_dir": str(p_dir),
        },
    }
    (champions_dir / "champions.json").write_text(json.dumps(champions), encoding="utf-8")

    splits_dir = tmp_path / "reports" / "splits"
    splits_dir.mkdir(parents=True)
    (splits_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset_sha256": "abc123sha",
                "total_locked_rows": 16338,
                "unique_clusters": 16059,
                "splits": {
                    "train": {"rows": 11669},
                    "val": {"rows": 2335},
                    "test": {"rows": 2334},
                },
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_export_hf_bundle_is_portable_and_clean(tmp_path: Path) -> None:
    root = _setup_fake_project(tmp_path)
    out_dir = root / "dist" / "hf-model"
    summary = export_hf_model_bundle(output_dir=out_dir, project_root=root)

    assert Path(summary["manifest_path"]).is_file()
    assert Path(summary["checksums_path"]).is_file()
    assert Path(summary["readme_path"]).is_file()
    assert (out_dir / "queue" / "model.joblib").is_file()
    assert (out_dir / "priority" / "model.joblib").is_file()

    # No raw dataset CSV/parquet files inside dist/hf-model.
    all_files = [p.name for p in out_dir.rglob("*") if p.is_file()]
    assert sorted(all_files) == sorted(
        ["README.md", "champions.json", "checksums.sha256", "model.joblib", "model.joblib"]
    )
    assert not any(f.endswith((".csv", ".parquet")) for f in all_files)

    manifest_txt = (out_dir / "champions.json").read_text(encoding="utf-8")
    checksum_txt = (out_dir / "checksums.sha256").read_text(encoding="utf-8")
    readme_txt = (out_dir / "README.md").read_text(encoding="utf-8")

    for label, content in (
        ("champions.json", manifest_txt),
        ("checksums.sha256", checksum_txt),
        ("README.md", readme_txt),
    ):
        assert "\\" not in content, f"Backslash found in {label}"
        assert not re.search(r"[A-Za-z]:[/\\]", content), f"Windows drive path in {label}"

    manifest = json.loads(manifest_txt)
    assert manifest["queue"]["artifact_path"] == "queue/model.joblib"
    assert manifest["priority"]["artifact_path"] == "priority/model.joblib"
    assert manifest["queue"]["sha256"] == compute_sha256(out_dir / "queue" / "model.joblib")
    assert manifest["priority"]["sha256"] == compute_sha256(out_dir / "priority" / "model.joblib")
    assert manifest["confidence_thresholds"] == {"queue": 0.45, "priority": 0.52}
    assert "Tobi-Bueck/customer-support-tickets" in readme_txt
    assert "CC BY-NC 4.0" in readme_txt
    assert "Limitations" in readme_txt


def test_load_relocated_relative_manifest_succeeds(tmp_path: Path) -> None:
    root = _setup_fake_project(tmp_path)
    out_dir = root / "dist" / "hf-model"
    export_hf_model_bundle(output_dir=out_dir, project_root=root)

    # Relocate bundle to an isolated path and remove original artifacts to prove portability.
    relocated = tmp_path / "portable_copy"
    shutil.copytree(out_dir, relocated)
    shutil.rmtree(root / "models")

    predictor = SmartSupportPredictor.from_champion_manifest(relocated / "champions.json")
    res = predictor.predict_formatted_texts(["VPN issue"], ["cannot connect to vpn server"])
    assert len(res) == 1
    assert res[0]["queue"] in {"Technical Support", "Billing and Payments"}
    assert res[0]["priority"] in {"high", "low"}


def test_checksum_mismatch_raises_before_joblib_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_fake_project(tmp_path)
    out_dir = root / "dist" / "hf-model"
    export_hf_model_bundle(output_dir=out_dir, project_root=root)

    # Tamper with queue model bytes after export.
    q_file = out_dir / "queue" / "model.joblib"
    q_file.write_bytes(q_file.read_bytes() + b"tampered")

    called = False

    def _forbid_joblib_load(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("joblib.load must not be called when checksum verification fails")

    monkeypatch.setattr(joblib, "load", _forbid_joblib_load)

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        SmartSupportPredictor.from_champion_manifest(out_dir / "champions.json")
    assert called is False

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        verify_file_sha256(q_file, "0" * 64)


def test_load_from_huggingface_hub_with_pinned_revision_and_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _setup_fake_project(tmp_path)
    out_dir = root / "dist" / "hf-model"
    export_hf_model_bundle(output_dir=out_dir, project_root=root)

    seen_calls: list[tuple[str, str, str | None]] = []

    def _fake_hf_hub_download(**kwargs: object) -> str:
        repo_id = str(kwargs["repo_id"])
        filename = str(kwargs["filename"])
        revision = kwargs.get("revision")
        seen_calls.append((repo_id, filename, str(revision) if revision else None))
        return str(out_dir / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_hf_hub_download)

    predictor = SmartSupportPredictor.from_huggingface_hub(
        repo_id="shaikhadnan0123/smartsupport-models",
        revision="deadbeef1234",
        cache_dir=tmp_path / "hf_cache",
    )
    assert predictor.model_source == "hf:shaikhadnan0123/smartsupport-models@deadbeef1234"
    assert seen_calls == [
        ("shaikhadnan0123/smartsupport-models", "champions.json", "deadbeef1234"),
        ("shaikhadnan0123/smartsupport-models", "queue/model.joblib", "deadbeef1234"),
        ("shaikhadnan0123/smartsupport-models", "priority/model.joblib", "deadbeef1234"),
    ]
    out = predictor.predict_formatted_texts(["Billing"], ["invoice charge refund"])
    assert out[0]["queue"] == "Billing and Payments"
