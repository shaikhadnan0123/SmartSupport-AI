"""SQLAlchemy prediction and agent feedback persistence (SQLite local / PostgreSQL ready)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """Declarative base for SmartSupport AI logs."""


class PredictionLog(Base):
    """Stores PII-redacted inference predictions for monitoring, drift, and traceability."""

    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    redacted_text: Mapped[str] = mapped_column(Text)
    pii_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    pii_entity_count: Mapped[int] = mapped_column(Integer, default=0)
    queue_pred: Mapped[str] = mapped_column(String(128), index=True)
    queue_confidence: Mapped[float] = mapped_column(Float)
    priority_pred: Mapped[str] = mapped_column(String(32), index=True)
    priority_confidence: Mapped[float] = mapped_column(Float)
    sla_risk_level: Mapped[str] = mapped_column(String(32))
    sla_risk_score: Mapped[float] = mapped_column(Float)
    needs_human_review: Mapped[bool] = mapped_column(Boolean, default=False)
    sentiment: Mapped[str] = mapped_column(String(32), default="neutral")
    key_phrases_json: Mapped[str] = mapped_column(Text, default="[]")
    queue_model_version: Mapped[str] = mapped_column(String(128))
    priority_model_version: Mapped[str] = mapped_column(String(128))
    latency_ms: Mapped[float] = mapped_column(Float)
    text_word_count: Mapped[int] = mapped_column(Integer, default=0)
    text_char_count: Mapped[int] = mapped_column(Integer, default=0)


class AgentFeedback(Base):
    """Stores human-in-the-loop agent corrections for future retraining."""

    __tablename__ = "agent_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[str] = mapped_column(String(64), index=True)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    corrected_queue: Mapped[str | None] = mapped_column(String(128), nullable=True)
    corrected_priority: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reviewer_id: Mapped[str] = mapped_column(String(64), default="agent")
    agent_notes: Mapped[str | None] = mapped_column(Text, nullable=True)


class TicketLogStore:
    """Thread-safe repository around SQLAlchemy SessionLocal."""

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or os.environ.get("DATABASE_URL")
        if not url:
            db_file = Path("smartsupport_logs.db").resolve()
            url = f"sqlite:///{db_file.as_posix()}"
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def log_prediction(self, record: dict[str, Any]) -> None:
        """Persist one redacted prediction log row."""
        row = PredictionLog(
            prediction_id=str(record["prediction_id"]),
            redacted_text=str(record["redacted_text"]),
            pii_detected=bool(record["pii_detected"]),
            pii_entity_count=int(record["pii_entity_count"]),
            queue_pred=str(record["queue_pred"]),
            queue_confidence=float(record["queue_confidence"]),
            priority_pred=str(record["priority_pred"]),
            priority_confidence=float(record["priority_confidence"]),
            sla_risk_level=str(record["sla_risk_level"]),
            sla_risk_score=float(record["sla_risk_score"]),
            needs_human_review=bool(record["needs_human_review"]),
            sentiment=str(record.get("sentiment", "neutral")),
            key_phrases_json=json.dumps(record.get("key_phrases", [])),
            queue_model_version=str(record["queue_model_version"]),
            priority_model_version=str(record["priority_model_version"]),
            latency_ms=float(record["latency_ms"]),
            text_word_count=int(record.get("text_word_count", 0)),
            text_char_count=int(record.get("text_char_count", 0)),
        )
        with Session(self.engine) as session:
            session.add(row)
            session.commit()

    def save_feedback(
        self,
        *,
        prediction_id: str,
        corrected_queue: str | None = None,
        corrected_priority: str | None = None,
        reviewer_id: str = "agent",
        agent_notes: str | None = None,
    ) -> dict[str, Any]:
        """Record an agent correction linked to a prediction_id."""
        with self._session_factory() as session:
            exists = session.scalar(
                select(PredictionLog.prediction_id).where(
                    PredictionLog.prediction_id == prediction_id
                )
            )
            if exists is None:
                raise KeyError(f"Prediction ID '{prediction_id}' not found.")

            fb = AgentFeedback(
                prediction_id=prediction_id,
                corrected_queue=corrected_queue,
                corrected_priority=corrected_priority,
                reviewer_id=reviewer_id,
                agent_notes=agent_notes,
            )
            session.add(fb)
            session.commit()
            session.refresh(fb)
            return {
                "feedback_id": fb.id,
                "prediction_id": fb.prediction_id,
                "corrected_queue": fb.corrected_queue,
                "corrected_priority": fb.corrected_priority,
                "reviewer_id": fb.reviewer_id,
                "created_at_utc": fb.created_at_utc.isoformat(),
            }

    def fetch_recent_predictions(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return recent prediction rows ordered newest first."""
        with self._session_factory() as session:
            rows = session.scalars(
                select(PredictionLog).order_by(PredictionLog.id.desc()).limit(limit)
            ).all()
            return [
                {
                    "prediction_id": r.prediction_id,
                    "created_at_utc": r.created_at_utc.isoformat(),
                    "redacted_text": r.redacted_text,
                    "pii_detected": r.pii_detected,
                    "queue_pred": r.queue_pred,
                    "queue_confidence": r.queue_confidence,
                    "priority_pred": r.priority_pred,
                    "priority_confidence": r.priority_confidence,
                    "sla_risk_level": r.sla_risk_level,
                    "sla_risk_score": r.sla_risk_score,
                    "needs_human_review": r.needs_human_review,
                    "sentiment": r.sentiment,
                    "key_phrases": json.loads(r.key_phrases_json),
                    "queue_model_version": r.queue_model_version,
                    "priority_model_version": r.priority_model_version,
                    "latency_ms": r.latency_ms,
                    "text_word_count": r.text_word_count,
                }
                for r in rows
            ]

    def fetch_feedback_dataset(self) -> list[dict[str, Any]]:
        """Join agent corrections with redacted ticket texts for future retraining."""
        with self._session_factory() as session:
            stmt = (
                select(AgentFeedback, PredictionLog)
                .join(
                    PredictionLog,
                    AgentFeedback.prediction_id == PredictionLog.prediction_id,
                )
                .order_by(AgentFeedback.id.desc())
            )
            results = session.execute(stmt).all()
            return [
                {
                    "feedback_id": fb.id,
                    "prediction_id": fb.prediction_id,
                    "redacted_text": log.redacted_text,
                    "original_queue": log.queue_pred,
                    "corrected_queue": fb.corrected_queue or log.queue_pred,
                    "original_priority": log.priority_pred,
                    "corrected_priority": fb.corrected_priority or log.priority_pred,
                    "reviewer_id": fb.reviewer_id,
                    "agent_notes": fb.agent_notes,
                    "created_at_utc": fb.created_at_utc.isoformat(),
                }
                for fb, log in results
            ]

    def get_summary_stats(self) -> dict[str, Any]:
        """Compute aggregate counts and human-review rates from prediction logs."""
        with self._session_factory() as session:
            total_preds = session.scalar(select(func.count(PredictionLog.id))) or 0
            total_fb = session.scalar(select(func.count(AgentFeedback.id))) or 0
            review_cnt = (
                session.scalar(
                    select(func.count(PredictionLog.id)).where(
                        PredictionLog.needs_human_review.is_(True)
                    )
                )
                or 0
            )
            pii_cnt = (
                session.scalar(
                    select(func.count(PredictionLog.id)).where(PredictionLog.pii_detected.is_(True))
                )
                or 0
            )
            avg_lat = session.scalar(select(func.avg(PredictionLog.latency_ms))) or 0.0
            return {
                "total_predictions": int(total_preds),
                "total_feedback": int(total_fb),
                "human_review_count": int(review_cnt),
                "human_review_rate": round(review_cnt / total_preds, 4) if total_preds else 0.0,
                "pii_flagged_count": int(pii_cnt),
                "avg_latency_ms": round(float(avg_lat), 2),
            }
