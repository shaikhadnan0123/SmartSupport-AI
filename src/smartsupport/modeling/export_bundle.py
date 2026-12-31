"""Export portable Hugging Face model bundle with relative paths, checksums, and model card."""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from smartsupport.config import get_project_root
from smartsupport.data.download import compute_sha256

_WINDOWS_ABS_PATH_RE = re.compile(r"[A-Za-z]:[/\\]")


def _resolve_source_model_file(entry: dict[str, Any], root: Path) -> Path:
    """Resolve the trained champion joblib file from local champions.json metadata."""
    task = str(entry["task"])
    model_name = str(entry["model_name"])
    filename = "classifier.joblib" if model_name == "minilm_logreg" else "model.joblib"

    candidates: list[Path] = []
    if "artifact_path" in entry:
        candidates.append(root / str(entry["artifact_path"]))
    if "artifact_dir" in entry:
        candidates.append(Path(str(entry["artifact_dir"])) / filename)
    candidates.append(root / "models" / "artifacts" / task / model_name / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Champion artifact for task='{task}' model='{model_name}' not found. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def _assert_no_windows_paths(text: str, *, label: str) -> None:
    if "\\" in text or _WINDOWS_ABS_PATH_RE.search(text):
        raise ValueError(f"Generated {label} must not contain Windows paths or backslashes.")


def _render_hf_model_card(
    *,
    manifest: dict[str, Any],
    split_manifest: dict[str, Any] | None,
) -> str:
    """Build a Hugging Face Model Card README.md with attribution, CC BY-NC 4.0, and metrics."""
    q = manifest["queue"]
    p = manifest["priority"]
    q_m = q.get("metrics", {})
    p_m = p.get("metrics", {})

    splits = (split_manifest or {}).get("splits", {})
    train_rows = splits.get("train", {}).get("rows", "N/A")
    val_rows = splits.get("val", {}).get("rows", "N/A")
    test_rows = splits.get("test", {}).get("rows", "N/A")
    total_rows = (split_manifest or {}).get("total_locked_rows", "N/A")
    clusters = (split_manifest or {}).get("unique_clusters", "N/A")

    def _fmt_num(val: Any, digits: int = 4) -> str:
        if val is None:
            return "N/A"
        return f"{float(val):.{digits}f}"

    lines = [
        "---",
        "license: cc-by-nc-4.0",
        "language:",
        "- en",
        "library_name: scikit-learn",
        "datasets:",
        f"- {manifest['dataset_repo_id']}",
        "tags:",
        "- text-classification",
        "- customer-support",
        "- ticket-routing",
        "- mlflow",
        "- smartsupport-ai",
        "---",
        "",
        "# SmartSupport AI — Enterprise Ticket Triage Champions",
        "",
        "Portable `scikit-learn` champion models for **SmartSupport AI** predicting:",
        "",
        "1. **`queue` (10 classes):** Support team routing destination.",
        "2. **`priority` (3 classes: `high`, `medium`, `low`):** Ticket urgency level.",
        "",
        "Both champions use `TfidfVectorizer(ngram_range=(1, 2), max_features=40000, min_df=2, "
        "sublinear_tf=True)` with Platt-calibrated `CalibratedClassifierCV(LinearSVC(C=1.0, "
        "class_weight='balanced'), cv=3, method='sigmoid')`, selected via a multi-metric "
        "promotion gate (macro-F1, recall, p95 CPU latency, and artifact size) over a 5-model "
        "ladder including Logistic Regression, MiniLM embeddings, DistilBERT, and ONNX.",
        "",
        "## Bundle Contents (No Raw Dataset Included)",
        "",
        f"- `{q['artifact_path']}` (SHA-256: `{q['sha256']}`)",
        f"- `{p['artifact_path']}` (SHA-256: `{p['sha256']}`)",
        "- `champions.json` — portable manifest, labels, thresholds, MLflow run IDs, and SHA-256s",
        "- `checksums.sha256` — SHA-256 checksum manifest verified before `joblib.load`",
        "",
        "No raw or processed dataset CSV/Parquet files are included in this model bundle.",
        "",
        "## Dataset Attribution & License (CC BY-NC 4.0)",
        "",
        f"- **Dataset:** `{manifest['dataset_repo_id']}` (`{manifest['dataset_filename']}`)",
        "- **License:** **CC BY-NC 4.0** (Attribution-NonCommercial 4.0 International)",
        f"- **Dataset SHA-256:** `{manifest.get('dataset_sha256') or 'unknown'}`",
        "- **Non-Commercial Notice:** Trained strictly for non-commercial learning, evaluation, "
        "and portfolio demonstration with attribution to the upstream dataset author "
        "(`Tobi-Bueck`). Do not use for commercial deployment without obtaining an appropriate "
        "commercial license or retraining on commercially licensed enterprise data.",
        "",
        "## Locked Split Summary (`en`)",
        "",
        "Grouped by TF-IDF near-duplicate clusters (`>= 0.90` cosine) using `StratifiedGroupKFold` "
        "to prevent paraphrase leakage across splits, with post-resolution `answer`, `version`, "
        "`type`, and `tag_1..tag_8` excluded from model inputs:",
        "",
        f"- **Total locked English tickets:** `{total_rows:,}` across `{clusters:,}` clusters"
        if isinstance(total_rows, int) and isinstance(clusters, int)
        else f"- **Total locked English tickets:** `{total_rows}` across `{clusters}` clusters",
        f"- **Train / Val / Test:** `{train_rows}` / `{val_rows}` / `{test_rows}`",
        "",
        "## Validation & Test Metrics",
        "",
        "| Task | Model | MLflow Run ID | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | "
        "Top / Min Recall | p95 (ms) | Size (MB) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| `queue` | `{q['model_name']}` (v{q['model_version']}) | `{q['run_id']}` | "
            f"{_fmt_num(q_m.get('val_macro_f1'))} | {_fmt_num(q_m.get('val_accuracy'))} | "
            f"{_fmt_num(q_m.get('test_macro_f1'))} | {_fmt_num(q_m.get('test_accuracy'))} | "
            f"{_fmt_num(q_m.get('test_min_class_recall'))} (min class) | "
            f"{_fmt_num(q_m.get('val_latency_p95_ms'), 2)} | "
            f"{_fmt_num(q_m.get('model_size_mb'), 2)} |"
        ),
        (
            f"| `priority` | `{p['model_name']}` (v{p['model_version']}) | `{p['run_id']}` | "
            f"{_fmt_num(p_m.get('val_macro_f1'))} | {_fmt_num(p_m.get('val_accuracy'))} | "
            f"{_fmt_num(p_m.get('test_macro_f1'))} | {_fmt_num(p_m.get('test_accuracy'))} | "
            f"{_fmt_num(p_m.get('test_high_priority_recall'))} (high priority) | "
            f"{_fmt_num(p_m.get('val_latency_p95_ms'), 2)} | "
            f"{_fmt_num(p_m.get('model_size_mb'), 2)} |"
        ),
        "",
        "## Intended Use & Limitations",
        "",
        "- **Intended use:** Non-commercial MLOps portfolio demonstration of automated ticket "
        "queue routing, urgency scoring, calibrated human-review flagging "
        "(`queue < 0.45`, `priority < 0.52`), and PII-redacted inference pipelines.",
        "- **Synthetic / pre-masked dataset artifact:** The upstream dataset contains synthetic "
        "and pre-masked tickets (e.g., `<tel_num>`, `<acc_num>`), so benchmark metrics do not "
        "represent real production customer accuracy.",
        "- **No `critical` priority label:** Only `high`, `medium`, and `low` exist in the "
        "audited file.",
        "- **No SLA timestamps:** The upstream CSV contains zero created/resolved timestamps or "
        "breach labels; SLA risk scoring in the SmartSupport AI API is strictly rule-based.",
        "- **Human-in-the-loop required:** Predictions below calibrated thresholds should be "
        "routed to human review rather than auto-resolved.",
        "- **Input format:** Expects formatted text `Subject: <subject>` + newline + "
        "`Body: <body>` with HTML `<br>` tags stripped.",
        "",
    ]
    return "\n".join(lines)


def export_hf_model_bundle(
    *,
    champions_manifest_path: Path | None = None,
    split_manifest_path: Path | None = None,
    output_dir: Path | None = None,
    queue_confidence_threshold: float = 0.45,
    priority_confidence_threshold: float = 0.52,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Export queue & priority champion artifacts into a portable dist/hf-model/ bundle."""
    root = project_root or get_project_root()
    champ_path = champions_manifest_path or (root / "reports" / "models" / "champions.json")
    split_path = split_manifest_path or (root / "reports" / "splits" / "split_manifest.json")
    out_dir = output_dir or (root / "dist" / "hf-model")

    if not champ_path.exists():
        raise FileNotFoundError(f"Champions manifest not found at {champ_path}")

    source_champions: dict[str, Any] = json.loads(champ_path.read_text(encoding="utf-8"))
    split_manifest: dict[str, Any] | None = (
        json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else None
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    expected_files: set[Path] = set()

    exported_tasks: dict[str, Any] = {}
    checksum_lines: list[str] = []

    for task in ("queue", "priority"):
        if task not in source_champions:
            raise KeyError(f"Expected champion entry for '{task}' in {champ_path}")
        entry = source_champions[task]
        src_file = _resolve_source_model_file(entry, root)
        rel_posix = f"{task}/{src_file.name}"
        dest_file = out_dir / task / src_file.name
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dest_file)
        expected_files.add(dest_file.resolve())

        # Verify model loads cleanly and extract authoritative class labels.
        loaded_obj = joblib.load(dest_file)
        if hasattr(loaded_obj, "classes_"):
            labels = [str(c) for c in loaded_obj.classes_]
        elif isinstance(loaded_obj, dict) and "labels" in loaded_obj:
            labels = [str(c) for c in loaded_obj["labels"]]
        else:
            raise ValueError(f"Could not inspect class labels from exported model {dest_file}")

        sha256 = compute_sha256(dest_file)
        size_bytes = dest_file.stat().st_size
        checksum_lines.append(f"{sha256}  {rel_posix}")

        metric_keys = (
            "val_accuracy",
            "val_macro_f1",
            "val_weighted_f1",
            "val_min_class_recall",
            "val_high_priority_recall",
            "test_accuracy",
            "test_macro_f1",
            "test_weighted_f1",
            "test_min_class_recall",
            "test_high_priority_recall",
            "val_latency_p50_ms",
            "val_latency_p95_ms",
            "model_size_mb",
        )
        metrics = {k: entry[k] for k in metric_keys if k in entry and entry[k] is not None}

        exported_tasks[task] = {
            "task": task,
            "model_name": str(entry["model_name"]),
            "model_version": str(entry.get("model_version", "1")),
            "run_id": str(entry.get("run_id", "local")),
            "artifact_path": rel_posix,
            "sha256": sha256,
            "size_bytes": int(size_bytes),
            "labels": labels,
            "metrics": metrics,
        }

    bundle_manifest: dict[str, Any] = {
        "bundle_format_version": "1.0",
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "dataset_repo_id": "Tobi-Bueck/customer-support-tickets",
        "dataset_filename": "aa_dataset-tickets-multi-lang-5-2-50-version.csv",
        "dataset_license": "CC BY-NC 4.0",
        "dataset_sha256": (split_manifest or {}).get("dataset_sha256"),
        "confidence_thresholds": {
            "queue": float(queue_confidence_threshold),
            "priority": float(priority_confidence_threshold),
        },
        "queue": exported_tasks["queue"],
        "priority": exported_tasks["priority"],
    }

    manifest_json = json.dumps(bundle_manifest, indent=2, ensure_ascii=False)
    _assert_no_windows_paths(manifest_json, label="champions.json")
    manifest_out = out_dir / "champions.json"
    manifest_out.write_text(manifest_json + "\n", encoding="utf-8")

    checksum_text = "\n".join(checksum_lines) + "\n"
    _assert_no_windows_paths(checksum_text, label="checksums.sha256")
    checksum_out = out_dir / "checksums.sha256"
    checksum_out.write_text(checksum_text, encoding="utf-8")

    model_card = _render_hf_model_card(manifest=bundle_manifest, split_manifest=split_manifest)
    _assert_no_windows_paths(model_card, label="README.md")
    readme_out = out_dir / "README.md"
    readme_out.write_text(model_card, encoding="utf-8")

    expected_files.update(
        {manifest_out.resolve(), checksum_out.resolve(), readme_out.resolve()}
    )
    for existing in out_dir.rglob("*"):
        if existing.is_file() and existing.resolve() not in expected_files:
            existing.unlink()

    return {
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_out),
        "checksums_path": str(checksum_out),
        "readme_path": str(readme_out),
        "queue_sha256": exported_tasks["queue"]["sha256"],
        "priority_sha256": exported_tasks["priority"]["sha256"],
    }
