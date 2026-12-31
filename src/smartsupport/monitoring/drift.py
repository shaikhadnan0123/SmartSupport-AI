"""Statistical drift monitoring using Population Stability Index (PSI) and shift alerts."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_psi(expected_probs: np.ndarray, actual_probs: np.ndarray, eps: float = 1e-4) -> float:
    """Compute Population Stability Index between expected and actual bin proportions."""
    exp = np.maximum(np.asarray(expected_probs, dtype=np.float64), eps)
    act = np.maximum(np.asarray(actual_probs, dtype=np.float64), eps)
    exp = exp / np.sum(exp)
    act = act / np.sum(act)
    return round(float(np.sum((act - exp) * np.log(act / exp))), 4)


def _psi_severity(psi: float) -> str:
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate_shift"
    return "significant_drift"


def build_drift_baseline(
    *,
    val_df: pd.DataFrame,
    queue_proba: np.ndarray,
    priority_proba: np.ndarray,
    out_path: Path,
) -> dict[str, Any]:
    """Capture validation-split reference distributions for drift monitoring."""
    word_counts = val_df["text"].astype(str).str.split().str.len().to_numpy(dtype=np.float64)
    word_edges = np.quantile(word_counts, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]).tolist()
    # Ensure strictly increasing bin edges.
    for i in range(1, len(word_edges)):
        if word_edges[i] <= word_edges[i - 1]:
            word_edges[i] = word_edges[i - 1] + 1.0

    word_hist, _ = np.histogram(word_counts, bins=word_edges)
    word_probs = (word_hist / max(1, np.sum(word_hist))).tolist()

    conf_edges = [0.0, 0.4, 0.6, 0.75, 0.9, 1.0001]
    q_conf = np.max(queue_proba, axis=1)
    p_conf = np.max(priority_proba, axis=1)
    q_conf_hist, _ = np.histogram(q_conf, bins=conf_edges)
    p_conf_hist, _ = np.histogram(p_conf, bins=conf_edges)

    q_dist = val_df["queue"].value_counts(normalize=True).to_dict()
    p_dist = val_df["priority"].value_counts(normalize=True).to_dict()

    baseline = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "reference_rows": int(len(val_df)),
        "word_count_bin_edges": [round(float(x), 3) for x in word_edges],
        "word_count_probs": [round(float(x), 4) for x in word_probs],
        "confidence_bin_edges": conf_edges,
        "queue_confidence_probs": [
            round(float(x), 4) for x in (q_conf_hist / max(1, np.sum(q_conf_hist)))
        ],
        "priority_confidence_probs": [
            round(float(x), 4) for x in (p_conf_hist / max(1, np.sum(p_conf_hist)))
        ],
        "queue_label_probs": {str(k): round(float(v), 4) for k, v in q_dist.items()},
        "priority_label_probs": {str(k): round(float(v), 4) for k, v in p_dist.items()},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return baseline


def compute_drift_report(
    *,
    baseline: dict[str, Any],
    recent_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare recent logged predictions against reference baseline distributions."""
    n = len(recent_logs)
    if n < 5:
        return {
            "status": "insufficient_samples",
            "sample_count": n,
            "message": "Need at least 5 logged predictions to compute statistical drift PSI.",
            "metrics": {},
        }

    words = np.array([int(r.get("text_word_count", 0)) for r in recent_logs], dtype=np.float64)
    w_edges = baseline["word_count_bin_edges"]
    # Clamp edge values so extreme production inputs land in outer bins cleanly.
    w_clipped = np.clip(words, w_edges[0], w_edges[-1] - 1e-6)
    w_hist, _ = np.histogram(w_clipped, bins=w_edges)
    psi_words = compute_psi(baseline["word_count_probs"], w_hist / max(1, np.sum(w_hist)))

    c_edges = baseline["confidence_bin_edges"]
    q_confs = np.clip([float(r["queue_confidence"]) for r in recent_logs], 0.0, 1.0)
    p_confs = np.clip([float(r["priority_confidence"]) for r in recent_logs], 0.0, 1.0)
    q_c_hist, _ = np.histogram(q_confs, bins=c_edges)
    p_c_hist, _ = np.histogram(p_confs, bins=c_edges)
    psi_q_conf = compute_psi(
        baseline["queue_confidence_probs"], q_c_hist / max(1, np.sum(q_c_hist))
    )
    psi_p_conf = compute_psi(
        baseline["priority_confidence_probs"], p_c_hist / max(1, np.sum(p_c_hist))
    )

    q_labels = sorted(baseline["queue_label_probs"].keys())
    q_counts = pd.Series([r["queue_pred"] for r in recent_logs]).value_counts()
    q_act = np.array([q_counts.get(lbl, 0) / n for lbl in q_labels], dtype=np.float64)
    q_exp = np.array([baseline["queue_label_probs"][lbl] for lbl in q_labels], dtype=np.float64)
    psi_q_lbl = compute_psi(q_exp, q_act)

    p_labels = sorted(baseline["priority_label_probs"].keys())
    p_counts = pd.Series([r["priority_pred"] for r in recent_logs]).value_counts()
    p_act = np.array([p_counts.get(lbl, 0) / n for lbl in p_labels], dtype=np.float64)
    p_exp = np.array([baseline["priority_label_probs"][lbl] for lbl in p_labels], dtype=np.float64)
    psi_p_lbl = compute_psi(p_exp, p_act)

    metrics = {
        "text_length_psi": {"psi": psi_words, "status": _psi_severity(psi_words)},
        "queue_confidence_psi": {"psi": psi_q_conf, "status": _psi_severity(psi_q_conf)},
        "priority_confidence_psi": {"psi": psi_p_conf, "status": _psi_severity(psi_p_conf)},
        "queue_label_psi": {"psi": psi_q_lbl, "status": _psi_severity(psi_q_lbl)},
        "priority_label_psi": {"psi": psi_p_lbl, "status": _psi_severity(psi_p_lbl)},
    }
    max_psi = max(v["psi"] for v in metrics.values())

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "status": _psi_severity(max_psi),
        "sample_count": n,
        "max_psi": max_psi,
        "mean_queue_confidence": round(float(np.mean(q_confs)), 4),
        "mean_priority_confidence": round(float(np.mean(p_confs)), 4),
        "human_review_rate": round(
            sum(1 for r in recent_logs if r.get("needs_human_review")) / n, 4
        ),
        "metrics": metrics,
    }
