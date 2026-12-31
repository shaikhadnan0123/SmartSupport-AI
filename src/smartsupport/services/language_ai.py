"""PII redaction, sentiment analysis, and key phrase extraction.

Uses Azure AI Language (free tier F0) when credentials are configured and enabled,
and provides a deterministic local fallback so PII is always redacted before logging.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{3,4}(?!\w)"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_ACCOUNT_OR_CARD_RE = re.compile(r"\b(?:\d[ -]*?){10,19}\b")
_DATASET_PLACEHOLDER_RE = re.compile(r"<(?:tel_num|acc_num|name|email)>", re.IGNORECASE)

_NEGATIVE_WORDS = frozenset(
    {
        "urgent",
        "urgently",
        "broken",
        "crash",
        "crashed",
        "down",
        "error",
        "fail",
        "failed",
        "failure",
        "outage",
        "breach",
        "critical",
        "unable",
        "cannot",
        "stuck",
        "frustrated",
        "unacceptable",
        "refund",
        "overcharged",
        "unauthorized",
        "blocked",
        "severe",
        "delay",
        "delayed",
    }
)

_POSITIVE_WORDS = frozenset(
    {
        "thanks",
        "thank",
        "appreciate",
        "helpful",
        "great",
        "resolved",
        "working",
        "awesome",
        "good",
        "pleased",
        "smooth",
        "excellent",
    }
)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "your",
        "have",
        "has",
        "was",
        "are",
        "not",
        "but",
        "can",
        "could",
        "would",
        "should",
        "please",
        "help",
        "team",
        "support",
        "customer",
        "dear",
        "hello",
        "regarding",
        "reaching",
        "out",
        "need",
        "issue",
        "problem",
        "subject",
        "body",
        "missing",
    }
)


@dataclass(frozen=True)
class PiiResult:
    """PII scan and redaction outcome."""

    pii_detected: bool
    redacted_text: str
    entities: list[dict[str, str]]
    provider: str


@dataclass(frozen=True)
class EnrichmentResult:
    """Combined PII, sentiment, and key phrase extraction result."""

    pii_detected: bool
    redacted_text: str
    pii_entities: list[dict[str, str]]
    sentiment: str
    sentiment_scores: dict[str, float]
    key_phrases: list[str]
    provider: str


def redact_pii_local(text: str) -> PiiResult:
    """Deterministically detect and redact PII patterns locally."""
    entities: list[dict[str, str]] = []
    redacted = text

    replacements: list[tuple[str, re.Pattern[str], str]] = [
        ("Email", _EMAIL_RE, "[REDACTED_EMAIL]"),
        ("IPAddress", _IPV4_RE, "[REDACTED_IP]"),
        ("PhoneNumber", _PHONE_RE, "[REDACTED_PHONE]"),
        ("AccountOrCardNumber", _ACCOUNT_OR_CARD_RE, "[REDACTED_ACCOUNT]"),
    ]

    for category, pattern, token in replacements:
        for _match in pattern.finditer(redacted):
            entities.append({"category": category, "masked_as": token})
        redacted = pattern.sub(token, redacted)

    for match in _DATASET_PLACEHOLDER_RE.finditer(redacted):
        entities.append({"category": "PreMaskedPlaceholder", "masked_as": match.group(0)})

    return PiiResult(
        pii_detected=len(entities) > 0,
        redacted_text=redacted,
        entities=entities,
        provider="local_fallback",
    )


def analyze_sentiment_local(text: str) -> tuple[str, dict[str, float]]:
    """Lightweight deterministic sentiment classifier fallback."""
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    neg_hits = sum(1 for tok in tokens if tok in _NEGATIVE_WORDS)
    pos_hits = sum(1 for tok in tokens if tok in _POSITIVE_WORDS)

    if neg_hits > pos_hits and neg_hits >= 1:
        neg_score = min(0.95, 0.55 + 0.1 * neg_hits)
        pos_score = round((1.0 - neg_score) * 0.25, 3)
        neu_score = round(max(0.0, 1.0 - neg_score - pos_score), 3)
        return "negative", {
            "positive": pos_score,
            "neutral": neu_score,
            "negative": round(neg_score, 3),
        }
    if pos_hits > neg_hits and pos_hits >= 1:
        pos_score = min(0.95, 0.55 + 0.1 * pos_hits)
        neg_score = round((1.0 - pos_score) * 0.2, 3)
        neu_score = round(max(0.0, 1.0 - pos_score - neg_score), 3)
        return "positive", {
            "positive": round(pos_score, 3),
            "neutral": neu_score,
            "negative": neg_score,
        }
    return "neutral", {"positive": 0.1, "neutral": 0.8, "negative": 0.1}


def extract_key_phrases_local(text: str, max_phrases: int = 5) -> list[str]:
    """Extract informative domain phrases locally from redacted text."""
    clean = re.sub(r"\[REDACTED_[A-Z_]+\]|<[a-z_]+>", " ", text)
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", clean.lower())
    filtered = [w for w in words if w not in _STOPWORDS]
    if not filtered:
        return []

    bigrams = [f"{a} {b}" for a, b in zip(filtered, filtered[1:], strict=False)]
    counts = Counter(bigrams)
    top_phrases = [phrase for phrase, cnt in counts.most_common(max_phrases) if cnt >= 2]
    if len(top_phrases) < max_phrases:
        uni_counts = Counter(filtered)
        for word, _ in uni_counts.most_common(max_phrases * 2):
            if word not in top_phrases and not any(word in p for p in top_phrases):
                top_phrases.append(word)
            if len(top_phrases) >= max_phrases:
                break
    return top_phrases[:max_phrases]


class TicketEnrichmentService:
    """Enrich tickets via Azure AI Language (when configured) or deterministic local fallback."""

    def __init__(
        self,
        *,
        azure_endpoint: str | None = None,
        azure_key: str | None = None,
        use_azure: bool | None = None,
    ) -> None:
        self.azure_endpoint = azure_endpoint or os.environ.get("AZURE_LANGUAGE_ENDPOINT", "")
        self.azure_key = azure_key or os.environ.get("AZURE_LANGUAGE_KEY", "")
        if use_azure is None:
            env_flag = os.environ.get("USE_AZURE_LANGUAGE", "false").lower() == "true"
            self.use_azure = env_flag and bool(self.azure_endpoint and self.azure_key)
        else:
            self.use_azure = use_azure and bool(self.azure_endpoint and self.azure_key)

    def _build_azure_client(self) -> Any:
        from azure.ai.textanalytics import TextAnalyticsClient
        from azure.core.credentials import AzureKeyCredential

        return TextAnalyticsClient(
            endpoint=self.azure_endpoint,
            credential=AzureKeyCredential(self.azure_key),
        )

    def enrich(self, text: str) -> EnrichmentResult:
        """Run PII redaction, sentiment, and key phrases on a single ticket."""
        if self.use_azure:
            try:
                return self._enrich_with_azure(text)
            except Exception:
                # Fall back cleanly to local deterministic PII redaction so logging stays safe.
                pass

        pii = redact_pii_local(text)
        sentiment, scores = analyze_sentiment_local(pii.redacted_text)
        phrases = extract_key_phrases_local(pii.redacted_text)
        return EnrichmentResult(
            pii_detected=pii.pii_detected,
            redacted_text=pii.redacted_text,
            pii_entities=pii.entities,
            sentiment=sentiment,
            sentiment_scores=scores,
            key_phrases=phrases,
            provider="local_fallback",
        )

    def _enrich_with_azure(self, text: str) -> EnrichmentResult:
        client = self._build_azure_client()
        pii_resp = client.recognize_pii_entities([text], language="en")[0]
        if pii_resp.is_error:
            raise RuntimeError(f"Azure PII error: {pii_resp.error.message}")

        redacted = pii_resp.redacted_text
        entities = [
            {"category": str(ent.category), "masked_as": f"[AZURE_{ent.category.upper()}]"}
            for ent in pii_resp.entities
        ]

        # Run second local pass to catch any residual placeholder/format patterns.
        local_check = redact_pii_local(redacted)
        if local_check.entities:
            redacted = local_check.redacted_text
            entities.extend(local_check.entities)

        sent_resp = client.analyze_sentiment([redacted], language="en")[0]
        if sent_resp.is_error:
            sentiment, scores = analyze_sentiment_local(redacted)
        else:
            sentiment = str(sent_resp.sentiment)
            cs = sent_resp.confidence_scores
            scores = {
                "positive": round(float(cs.positive), 3),
                "neutral": round(float(cs.neutral), 3),
                "negative": round(float(cs.negative), 3),
            }

        kp_resp = client.extract_key_phrases([redacted], language="en")[0]
        key_phrases = (
            extract_key_phrases_local(redacted)
            if kp_resp.is_error
            else [str(p) for p in kp_resp.key_phrases[:5]]
        )

        return EnrichmentResult(
            pii_detected=len(entities) > 0,
            redacted_text=redacted,
            pii_entities=entities,
            sentiment=sentiment,
            sentiment_scores=scores,
            key_phrases=key_phrases,
            provider="azure_ai_language",
        )
