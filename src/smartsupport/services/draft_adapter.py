"""Disabled-by-default Azure OpenAI draft-reply adapter interface.

Designed for future optional draft responses using PII-redacted ticket context and
strict token/cost guardrails. Disabled by default so the system requires zero paid LLM APIs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class DraftReplyResult:
    """Result returned by the draft-reply adapter."""

    enabled: bool
    status: str
    draft_reply: str | None
    reason: str


class DraftReplyAdapter(Protocol):
    """Protocol for optional ticket reply drafting backends."""

    def generate_draft(
        self,
        *,
        redacted_text: str,
        queue: str,
        priority: str,
    ) -> DraftReplyResult: ...


class AzureOpenAIDraftAdapter:
    """Disabled-by-default adapter for Azure OpenAI draft replies."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        endpoint: str | None = None,
        deployment: str | None = None,
        max_tokens: int = 200,
    ) -> None:
        if enabled is None:
            self.enabled = os.environ.get("ENABLE_AZURE_OPENAI", "false").lower() == "true"
        else:
            self.enabled = enabled
        self.endpoint = endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        self.deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
        self.max_tokens = max_tokens

    def generate_draft(
        self,
        *,
        redacted_text: str,
        queue: str,
        priority: str,
    ) -> DraftReplyResult:
        """Return disabled status unless explicitly opted in with valid endpoint config."""
        if not self.enabled:
            return DraftReplyResult(
                enabled=False,
                status="disabled_by_default",
                draft_reply=None,
                reason=(
                    "Azure OpenAI draft adapter is disabled by default "
                    "(set ENABLE_AZURE_OPENAI=true only with active credit & cost caps)."
                ),
            )
        if not (self.endpoint and self.deployment):
            return DraftReplyResult(
                enabled=False,
                status="missing_configuration",
                draft_reply=None,
                reason="AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_DEPLOYMENT not configured.",
            )
        # Future SDK call would send ONLY `redacted_text`, `queue`, `priority` with max_tokens cap.
        return DraftReplyResult(
            enabled=True,
            status="adapter_stub_ready",
            draft_reply=None,
            reason=(
                "Azure OpenAI SDK call intentionally left unexecuted until verified "
                "inside an active Azure credit budget."
            ),
        )
