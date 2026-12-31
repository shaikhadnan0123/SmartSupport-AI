"""Shared evaluation metrics, slice analysis, latency benchmarking, and plot artifacts."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{3,4}(?!\w)")


@dataclass(frozen=True)
class EvaluationResult:
    """Structured metrics and reports for one model on one split."""

    task: str
    split: str
    model_name: str
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    labels: list[str]
    slice_metrics: dict[str, dict[str, Any]]
    classification_report_text: str


def _mask_pii_preview(text: str, max_len: int = 180) -> str:
    masked = _EMAIL_RE.sub("[EMAIL]", str(text))
    masked = _PHONE_RE.sub("[PHONE]", masked)
    masked = " ".join(masked.split())
    return masked if len(masked) <= max_len else masked[: max_len - 3].rstrip() + "..."


def evaluate_predictions(
    *,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None,
    labels: Sequence[str],
    task: str,
    split: str,
    model_name: str,
    df_meta: pd.DataFrame | None = None,
) -> EvaluationResult:
    """Compute standardized multi-class, per-class, confidence, and slice metrics."""
    label_list = list(labels)
    y_t = list(y_true)
    y_p = list(y_pred)

    acc = float(accuracy_score(y_t, y_p))
    macro_f1 = float(f1_score(y_t, y_p, labels=label_list, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_t, y_p, labels=label_list, average="weighted", zero_division=0))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_t, y_p, labels=label_list, average=None, zero_division=0
    )
    per_class: dict[str, dict[str, float]] = {}
    recalls: list[float] = []
    for idx, lbl in enumerate(label_list):
        r_val = float(rec[idx])
        recalls.append(r_val)
        per_class[lbl] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(r_val, 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    metrics: dict[str, float] = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(float(np.mean(prec)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "min_class_recall": round(float(np.min(recalls)) if recalls else 0.0, 4),
    }

    if "high" in per_class:
        metrics["high_priority_recall"] = per_class["high"]["recall"]
        metrics["high_priority_f1"] = per_class["high"]["f1"]

    if y_proba is not None and len(y_proba) == len(y_t):
        max_conf = np.max(y_proba, axis=1)
        correct_mask = np.array([a == b for a, b in zip(y_t, y_p, strict=True)])
        metrics["mean_confidence"] = round(float(np.mean(max_conf)), 4)
        if np.any(correct_mask):
            metrics["mean_conf_correct"] = round(float(np.mean(max_conf[correct_mask])), 4)
        if np.any(~correct_mask):
            metrics["mean_conf_wrong"] = round(float(np.mean(max_conf[~correct_mask])), 4)

    cm = confusion_matrix(y_t, y_p, labels=label_list)
    report_txt = classification_report(
        y_t, y_p, labels=label_list, digits=4, zero_division=0
    )

    slice_metrics = _compute_slice_metrics(y_t, y_p, label_list, df_meta)

    return EvaluationResult(
        task=task,
        split=split,
        model_name=model_name,
        metrics=metrics,
        per_class=per_class,
        confusion_matrix=cm.tolist(),
        labels=label_list,
        slice_metrics=slice_metrics,
        classification_report_text=report_txt,
    )


def _compute_slice_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    df_meta: pd.DataFrame | None,
) -> dict[str, dict[str, Any]]:
    """Compute Responsible AI slice metrics across subject availability and ticket type."""
    if df_meta is None or len(df_meta) != len(y_true):
        return {}

    slices: dict[str, dict[str, Any]] = {}
    y_t_arr = np.array(y_true, dtype=object)
    y_p_arr = np.array(y_pred, dtype=object)

    if "subject_clean" in df_meta.columns:
        has_subj = (df_meta["subject_clean"].fillna("").astype(str).str.strip() != "").to_numpy()
        for name, mask in (("subject_present", has_subj), ("subject_missing", ~has_subj)):
            if np.any(mask):
                slices[name] = {
                    "count": int(np.sum(mask)),
                    "accuracy": round(float(accuracy_score(y_t_arr[mask], y_p_arr[mask])), 4),
                    "macro_f1": round(
                        float(
                            f1_score(
                                y_t_arr[mask],
                                y_p_arr[mask],
                                labels=labels,
                                average="macro",
                                zero_division=0,
                            )
                        ),
                        4,
                    ),
                }

    if "type" in df_meta.columns:
        for t_val in sorted(df_meta["type"].dropna().unique().tolist()):
            mask = (df_meta["type"] == t_val).to_numpy()
            if np.any(mask):
                slices[f"type_{t_val}"] = {
                    "count": int(np.sum(mask)),
                    "accuracy": round(float(accuracy_score(y_t_arr[mask], y_p_arr[mask])), 4),
                    "macro_f1": round(
                        float(
                            f1_score(
                                y_t_arr[mask],
                                y_p_arr[mask],
                                labels=labels,
                                average="macro",
                                zero_division=0,
                            )
                        ),
                        4,
                    ),
                }
    return slices


def measure_inference_latency(
    predict_single_fn: Callable[[str], Any],
    sample_texts: Sequence[str],
    *,
    warmup: int = 10,
    max_samples: int = 100,
) -> dict[str, float]:
    """Measure single-ticket CPU latency distribution (p50, p95, mean ms)."""
    texts = list(sample_texts[:max_samples])
    if not texts:
        return {"latency_p50_ms": 0.0, "latency_p95_ms": 0.0, "latency_mean_ms": 0.0}

    for i in range(min(warmup, len(texts))):
        predict_single_fn(texts[i])

    latencies_ms: list[float] = []
    for txt in texts:
        t0 = time.perf_counter()
        predict_single_fn(txt)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "latency_mean_ms": round(float(np.mean(arr)), 3),
    }


def get_artifact_size_mb(path: Path) -> float:
    """Compute file or directory size in megabytes."""
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 3)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 3)


def save_confusion_matrix_plot(
    cm: list[list[int]],
    labels: Sequence[str],
    out_path: Path,
    *,
    title: str,
) -> Path:
    """Save a row-normalized confusion matrix heatmap annotated with raw counts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.array(cm, dtype=np.float64)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm_arr / row_sums

    fig_size = max(6.5, len(labels) * 0.75)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.82))
    sns.heatmap(
        cm_norm,
        annot=cm_arr.astype(int),
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_error_examples(
    *,
    df: pd.DataFrame,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_proba: np.ndarray | None,
    labels: Sequence[str],
    out_path: Path,
    max_examples: int = 25,
) -> Path:
    """Save masked misclassified ticket examples for qualitative error analysis."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[dict[str, Any]] = []
    texts = df["text"].tolist()
    ticket_ids = df["ticket_id"].tolist() if "ticket_id" in df.columns else list(range(len(df)))

    for idx, (yt, yp) in enumerate(zip(y_true, y_pred, strict=True)):
        if yt == yp:
            continue
        conf = float(np.max(y_proba[idx])) if y_proba is not None else None
        errors.append(
            {
                "ticket_id": str(ticket_ids[idx]),
                "true_label": str(yt),
                "predicted_label": str(yp),
                "confidence": round(conf, 4) if conf is not None else None,
                "text_preview": _mask_pii_preview(texts[idx]),
            }
        )

    errors.sort(key=lambda r: r["confidence"] if r["confidence"] is not None else 0.0, reverse=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(errors[:max_examples], f, indent=2, ensure_ascii=False)
    return out_path
