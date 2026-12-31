"""Leakage-safe text preprocessing for SmartSupport AI tickets."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?(?:p|div|span|b|strong|i|em|ul|ol|li)\b[^>]*>", re.IGNORECASE)
_MULTI_WHITESPACE_RE = re.compile(r"\s+")

SAFE_INPUT_COLUMNS = ("subject", "body")
TARGET_COLUMNS = ("queue", "priority")
EXCLUDED_LEAKAGE_COLUMNS = ("answer", "version", "type")


def clean_ticket_field(value: Any) -> str:
    """Clean a single subject or body string while preserving semantic placeholders."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if pd.isna(value):
        return ""
    text = str(value)
    text = _HTML_BR_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    return _MULTI_WHITESPACE_RE.sub(" ", text).strip()


def format_ticket_input(subject: Any, body: Any) -> str:
    """Build deterministic intake-only model text from subject and body."""
    clean_subj = clean_ticket_field(subject)
    clean_body = clean_ticket_field(body)
    if clean_subj and clean_body:
        return f"Subject: {clean_subj}\nBody: {clean_body}"
    if clean_body:
        return f"Subject: (missing)\nBody: {clean_body}"
    if clean_subj:
        return f"Subject: {clean_subj}\nBody: (missing)"
    return ""


def build_model_input_series(df: pd.DataFrame) -> pd.Series:
    """Build cleaned intake text series from a ticket dataframe."""
    subjects = df["subject"].tolist() if "subject" in df.columns else [""] * len(df)
    bodies = df["body"].tolist() if "body" in df.columns else [""] * len(df)
    texts = [format_ticket_input(s, b) for s, b in zip(subjects, bodies, strict=True)]
    return pd.Series(texts, index=df.index, dtype="object")
