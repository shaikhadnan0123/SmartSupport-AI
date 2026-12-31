"""Pydantic v2 request and response schemas for the SmartSupport AI API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TicketPredictRequest(BaseModel):
    """Single support ticket prediction request."""

    subject: str | None = Field(
        default=None,
        max_length=500,
        description="Optional ticket subject.",
    )
    body: str = Field(..., min_length=3, max_length=8000, description="Support ticket body text.")
    ticket_age_hours: float = Field(
        default=0.0,
        ge=0.0,
        le=8760.0,
        description="Optional ticket age in hours for transparent rule-based SLA risk.",
    )
    include_draft_reply: bool = Field(
        default=False,
        description="Request optional draft reply from disabled-by-default Azure OpenAI adapter.",
    )


class BatchPredictRequest(BaseModel):
    """Batch ticket prediction request (bounded to protect CPU latency)."""

    tickets: list[TicketPredictRequest] = Field(..., min_length=1, max_length=50)


class SlaRiskResponse(BaseModel):
    """Transparent rule-based SLA risk payload."""

    risk_score: float
    risk_level: str
    target_response_hours: int
    basis: str
    reasons: list[str]


class TicketPredictResponse(BaseModel):
    """Complete enterprise ticket intelligence response."""

    prediction_id: str
    queue: str
    queue_confidence: float
    priority: str
    priority_confidence: float
    sla_risk: SlaRiskResponse
    needs_human_review: bool
    review_reasons: list[str]
    pii_detected: bool
    pii_entities: list[dict[str, str]]
    redacted_text: str
    sentiment: str
    sentiment_scores: dict[str, float]
    key_phrases: list[str]
    enrichment_provider: str
    queue_model_version: str
    priority_model_version: str
    latency_ms: float
    draft_reply_status: dict[str, Any] | None = None


class ErrorDetail(BaseModel):
    """Structured API error payload."""

    code: str
    message: str
    details: object | None = None


class ErrorResponse(BaseModel):
    """Standard top-level error envelope."""

    error: ErrorDetail


class CsvRowError(BaseModel):
    """Per-row CSV validation error details."""

    row: int
    message: str


class BatchPredictResponse(BaseModel):
    """Batch prediction wrapper."""

    count: int
    total_latency_ms: float
    predictions: list[TicketPredictResponse]
    truncated: bool = False
    total_rows_seen: int | None = None
    errors: list[CsvRowError] = Field(default_factory=list)


class AgentFeedbackRequest(BaseModel):
    """Agent correction submission for human-in-the-loop retraining capture."""

    prediction_id: str = Field(..., min_length=4, max_length=64)
    corrected_queue: str | None = Field(default=None, max_length=128)
    corrected_priority: str | None = Field(default=None, max_length=32)
    reviewer_id: str = Field(default="agent", min_length=1, max_length=64)
    agent_notes: str | None = Field(default=None, max_length=1000)


class AgentFeedbackResponse(BaseModel):
    """Confirmation payload after storing agent feedback."""

    feedback_id: int
    prediction_id: str
    corrected_queue: str | None
    corrected_priority: str | None
    reviewer_id: str
    created_at_utc: str
