"""Champion selection, promotion gate, and retraining verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GatePolicy:
    """Multi-metric promotion gate thresholds (never accuracy alone)."""

    min_macro_f1_gain: float = 0.0
    max_high_priority_recall_drop: float = 0.01
    max_min_class_recall_drop: float = 0.02
    max_p95_latency_ms: float = 250.0
    max_model_size_mb: float = 500.0


@dataclass(frozen=True)
class GateDecision:
    """Outcome of comparing a challenger candidate against the current champion."""

    approved: bool
    task: str
    challenger_name: str
    champion_name: str | None
    reasons: list[str]
    challenger_summary: dict[str, Any]


def evaluate_promotion_gate(
    *,
    task: str,
    challenger: dict[str, Any],
    champion: dict[str, Any] | None = None,
    policy: GatePolicy = GatePolicy(),
) -> GateDecision:
    """Decide whether a challenger model passes quality, recall, latency, and size gates."""
    reasons: list[str] = []
    passed = True

    p95 = float(challenger["val_latency_p95_ms"])
    size_mb = float(challenger["model_size_mb"])
    macro_f1 = float(challenger["val_macro_f1"])

    if p95 > policy.max_p95_latency_ms:
        passed = False
        reasons.append(
            f"p95 latency {p95:.2f} ms exceeds budget ({policy.max_p95_latency_ms:.2f} ms)."
        )
    if size_mb > policy.max_model_size_mb:
        passed = False
        reasons.append(
            f"model size {size_mb:.2f} MB exceeds budget ({policy.max_model_size_mb:.2f} MB)."
        )

    if champion is None:
        if passed:
            reasons.append("No existing champion; candidate satisfies latency and size budgets.")
        return GateDecision(
            approved=passed,
            task=task,
            challenger_name=str(challenger["model_name"]),
            champion_name=None,
            reasons=reasons,
            challenger_summary=challenger,
        )

    champ_f1 = float(champion["val_macro_f1"])
    if macro_f1 < champ_f1 + policy.min_macro_f1_gain:
        passed = False
        reasons.append(
            f"val_macro_f1 {macro_f1:.4f} did not beat champion {champ_f1:.4f} "
            f"(required +{policy.min_macro_f1_gain:.4f})."
        )

    if task == "priority" and "val_high_priority_recall" in challenger:
        ch_rec = float(challenger["val_high_priority_recall"])
        cp_rec = float(champion.get("val_high_priority_recall", 0.0))
        if ch_rec + policy.max_high_priority_recall_drop < cp_rec:
            passed = False
            reasons.append(
                f"high_priority_recall {ch_rec:.4f} regressed below champion {cp_rec:.4f}."
            )

    if task == "queue":
        ch_min = float(challenger.get("val_min_class_recall", 0.0))
        cp_min = float(champion.get("val_min_class_recall", 0.0))
        if ch_min + policy.max_min_class_recall_drop < cp_min:
            passed = False
            reasons.append(
                f"min_class_recall {ch_min:.4f} regressed below champion {cp_min:.4f}."
            )

    if passed:
        reasons.append(
            f"Improved/matched macro-F1 ({macro_f1:.4f} vs {champ_f1:.4f}) "
            f"within recall, latency ({p95:.2f} ms), and size ({size_mb:.2f} MB) gates."
        )

    return GateDecision(
        approved=passed,
        task=task,
        challenger_name=str(challenger["model_name"]),
        champion_name=str(champion["model_name"]),
        reasons=reasons,
        challenger_summary=challenger,
    )


def select_best_ladder_champion(
    candidates: list[dict[str, Any]],
    *,
    task: str,
    policy: GatePolicy = GatePolicy(),
) -> tuple[dict[str, Any], list[GateDecision]]:
    """Select the highest-scoring eligible model on the ladder under operational gates."""
    eligible = [
        c
        for c in candidates
        if float(c["val_latency_p95_ms"]) <= policy.max_p95_latency_ms
        and float(c["model_size_mb"]) <= policy.max_model_size_mb
    ]
    pool = eligible if eligible else candidates

    def _score_key(item: dict[str, Any]) -> tuple[float, float, float, float]:
        secondary = (
            float(item.get("val_high_priority_recall", 0.0))
            if task == "priority"
            else float(item.get("val_min_class_recall", 0.0))
        )
        # Prefer higher macro-F1, then secondary recall, then lower p95 latency, then smaller size.
        return (
            round(float(item["val_macro_f1"]), 4),
            round(secondary, 4),
            -float(item["val_latency_p95_ms"]),
            -float(item["model_size_mb"]),
        )

    sorted_pool = sorted(pool, key=_score_key, reverse=True)
    winner = sorted_pool[0]
    decisions = [
        evaluate_promotion_gate(
            task=task,
            challenger=c,
            champion=winner if c["model_name"] != winner["model_name"] else None,
            policy=policy,
        )
        for c in candidates
    ]
    return winner, decisions
