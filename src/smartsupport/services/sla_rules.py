"""Transparent rule-based SLA risk scoring.

Our dataset audit verified zero created/resolved timestamps and zero SLA breach labels.
Therefore SLA risk is computed honestly via deterministic business rules rather than
a fabricated ML classifier.
"""

from __future__ import annotations

from dataclasses import dataclass

_PRIORITY_BASE_RISK = {
    "high": 0.60,
    "medium": 0.30,
    "low": 0.10,
}

_PRIORITY_SLA_HOURS = {
    "high": 4,
    "medium": 24,
    "low": 72,
}

_CRITICAL_QUEUES = frozenset(
    {
        "Service Outages and Maintenance",
        "IT Support",
        "Technical Support",
        "Billing and Payments",
    }
)


@dataclass(frozen=True)
class SlaRiskResult:
    """Rule-based SLA breach risk assessment."""

    risk_score: float
    risk_level: str
    target_response_hours: int
    basis: str
    reasons: list[str]


def compute_sla_risk(
    *,
    priority: str,
    queue: str,
    ticket_age_hours: float = 0.0,
    sentiment: str = "neutral",
) -> SlaRiskResult:
    """Compute an explainable SLA risk score from priority, queue criticality, age, and tone."""
    norm_priority = priority.lower().strip()
    base_score = _PRIORITY_BASE_RISK.get(norm_priority, 0.30)
    target_hours = _PRIORITY_SLA_HOURS.get(norm_priority, 24)
    reasons: list[str] = [
        f"Priority '{norm_priority}' sets base risk={base_score:.2f} (target={target_hours}h)."
    ]

    score = base_score
    if queue in _CRITICAL_QUEUES:
        score += 0.15
        reasons.append(f"Queue '{queue}' is operationally sensitive (+0.15).")

    safe_age = max(0.0, float(ticket_age_hours))
    if safe_age > 0.0:
        age_ratio = safe_age / float(target_hours)
        age_bump = min(0.35, round(0.25 * age_ratio, 3))
        score += age_bump
        reasons.append(
            f"Ticket age {safe_age:.1f}h ({age_ratio:.2f}x SLA target) adds +{age_bump:.2f}."
        )

    if sentiment.lower() == "negative":
        score += 0.05
        reasons.append("Negative customer sentiment adds +0.05.")

    score = round(min(1.0, max(0.0, score)), 3)
    if score >= 0.70:
        level = "high"
    elif score >= 0.40:
        level = "medium"
    else:
        level = "low"

    return SlaRiskResult(
        risk_score=score,
        risk_level=level,
        target_response_hours=target_hours,
        basis="rule_based_transparent",
        reasons=reasons,
    )
