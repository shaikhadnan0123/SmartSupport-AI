"""Unit tests for promotion gate, drift PSI calculation, and baseline model pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from smartsupport.mlops.retrain_gate import (
    GatePolicy,
    evaluate_promotion_gate,
    select_best_ladder_champion,
)
from smartsupport.modeling.baselines import train_and_evaluate_baseline
from smartsupport.monitoring.drift import build_drift_baseline, compute_drift_report


def test_promotion_gate_rejects_accuracy_only_regression() -> None:
    champion = {
        "model_name": "tfidf_logreg",
        "val_macro_f1": 0.72,
        "val_high_priority_recall": 0.75,
        "val_min_class_recall": 0.50,
        "val_latency_p95_ms": 2.0,
        "model_size_mb": 5.0,
    }
    worse_recall_challenger = {
        "model_name": "heavy_model",
        "val_macro_f1": 0.73,
        "val_high_priority_recall": 0.65,
        "val_latency_p95_ms": 40.0,
        "model_size_mb": 250.0,
    }
    dec = evaluate_promotion_gate(
        task="priority",
        challenger=worse_recall_challenger,
        champion=champion,
        policy=GatePolicy(),
    )
    assert dec.approved is False
    assert any("high_priority_recall" in r for r in dec.reasons)

    better_challenger = {
        "model_name": "distilbert_onnx",
        "val_macro_f1": 0.76,
        "val_high_priority_recall": 0.78,
        "val_latency_p95_ms": 35.0,
        "model_size_mb": 255.0,
    }
    winner, _ = select_best_ladder_champion(
        [champion, worse_recall_challenger, better_challenger],
        task="priority",
        policy=GatePolicy(),
    )
    assert winner["model_name"] == "distilbert_onnx"


def test_drift_baseline_and_shift_detection(tmp_path: Path) -> None:
    queues = ["Billing and Payments" if i % 2 == 0 else "Technical Support" for i in range(30)]
    val_df = pd.DataFrame(
        {
            "text": ["hello billing error " * (i % 5 + 3) for i in range(30)],
            "queue": queues,
            "priority": ["high" if i % 3 == 0 else "medium" for i in range(30)],
        }
    )
    q_prob = np.tile([0.8, 0.2], (30, 1))
    p_prob = np.tile([0.75, 0.25], (30, 1))
    baseline = build_drift_baseline(
        val_df=val_df,
        queue_proba=q_prob,
        priority_proba=p_prob,
        out_path=tmp_path / "baseline.json",
    )

    shifted_logs = [
        {
            "text_word_count": 150,
            "queue_confidence": 0.35,
            "priority_confidence": 0.35,
            "queue_pred": "Billing and Payments",
            "priority_pred": "high",
            "needs_human_review": True,
        }
        for _ in range(15)
    ]
    report = compute_drift_report(baseline=baseline, recent_logs=shifted_logs)
    assert report["status"] == "significant_drift"
    assert report["max_psi"] >= 0.25


def test_baseline_trainer_runs_on_mini_splits(tmp_path: Path) -> None:
    rows = []
    for i in range(36):
        is_tech = i % 2 == 0
        rows.append(
            {
                "ticket_id": f"t_{i}",
                "text": (
                    f"Subject: VPN error {i}\nBody: Cannot connect to server {i}"
                    if is_tech
                    else f"Subject: Invoice {i}\nBody: Wrong billing payment {i}"
                ),
                "subject_clean": "VPN error" if is_tech else "Invoice",
                "queue": "Technical Support" if is_tech else "Billing and Payments",
                "priority": "high" if is_tech else "low",
                "type": "Incident",
            }
        )
    df = pd.DataFrame(rows)
    res = train_and_evaluate_baseline(
        model_name="tfidf_logreg",
        task="queue",
        train_df=df.iloc[:24].reset_index(drop=True),
        val_df=df.iloc[24:30].reset_index(drop=True),
        test_df=df.iloc[30:].reset_index(drop=True),
        artifact_root=tmp_path / "artifacts",
    )
    assert res.val_eval.metrics["macro_f1"] >= 0.8
    assert (tmp_path / "artifacts" / "queue" / "tfidf_logreg" / "model.joblib").exists()
