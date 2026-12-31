"""Dataset audit utilities for SmartSupport AI.

Performs provenance, language, missingness, exact/near-duplicate, label balance,
text-length, leakage, and placeholder/PII pattern checks before locking classes or splits.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from smartsupport.config import AuditConfig, DatasetConfig
from smartsupport.data.download import compute_sha256

_WHITESPACE_RE = re.compile(r"\s+")
_TIMESTAMP_COL_RE = re.compile(
    r"(date|time|timestamp|created|resolved|updated|closed|sla|breach|due)",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(r"(<[a-zA-Z0-9_.-]{2,40}>|\{\{[a-zA-Z0-9_ .-]{2,40}\}\})")

_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{3,4}(?!\w)"),
    "url": re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "long_digit_sequence": re.compile(r"\b\d{8,19}\b"),
}


def load_tickets_dataframe(csv_path: Path) -> pd.DataFrame:
    """Load the raw ticket CSV while preserving string columns cleanly."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found at {csv_path}. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(csv_path, low_memory=False)


def normalize_text(value: Any) -> str:
    """Convert value to stripped, whitespace-collapsed string; empty string for nulls."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if pd.isna(value):
        return ""
    return _WHITESPACE_RE.sub(" ", str(value)).strip()


def _preview_snippet(text: str, max_chars: int = 120) -> str:
    """Return a whitespace-collapsed, lightly masked snippet for safe audit reporting."""
    clean = normalize_text(text)
    clean = _PII_PATTERNS["email"].sub("[EMAIL]", clean)
    clean = _PII_PATTERNS["phone"].sub("[PHONE]", clean)
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def _build_text_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([""] * len(df), index=df.index, dtype="object")
    return df[col].map(normalize_text)


def build_combined_text(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
    """Join multiple text columns with spaces after normalizing nulls and whitespace."""
    if len(df) == 0:
        return pd.Series([], index=df.index, dtype="object")
    parts = [_build_text_series(df, col) for col in cols if col in df.columns]
    if not parts:
        return pd.Series([""] * len(df), index=df.index, dtype="object")
    combined = parts[0]
    for part in parts[1:]:
        combined = combined.str.cat(part, sep=" ")
    return combined.str.replace(_WHITESPACE_RE, " ", regex=True).str.strip()


def audit_schema_and_provenance(
    df: pd.DataFrame,
    *,
    csv_path: Path,
    dataset_cfg: DatasetConfig,
    sha256: str | None = None,
) -> dict[str, Any]:
    """Inspect file metadata, columns, dtypes, timestamps, and SLA field availability."""
    columns = [str(c) for c in df.columns]
    timestamp_cols = [c for c in columns if _TIMESTAMP_COL_RE.search(c)]
    file_sha256 = sha256 or (compute_sha256(csv_path) if csv_path.exists() else None)
    size_bytes = csv_path.stat().st_size if csv_path.exists() else 0

    return {
        "repo_id": dataset_cfg.repo_id,
        "filename": csv_path.name,
        "license": dataset_cfg.license,
        "attribution": dataset_cfg.attribution,
        "sha256": file_sha256,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "raw_row_count": int(len(df)),
        "column_count": int(len(columns)),
        "columns": columns,
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "timestamp_or_sla_columns_found": timestamp_cols,
        "has_timestamps": len(timestamp_cols) > 0,
        "sla_ml_feasible": False,
        "sla_note": (
            "No created/resolved timestamps or SLA breach columns exist; "
            "SLA risk must be implemented as an honest, transparent rule-based score."
            if not timestamp_cols
            else (
                "Potential timestamp/SLA columns detected; "
                "verify semantic meaning before modeling."
            )
        ),
    }


def audit_languages(df: pd.DataFrame, requested_language: str) -> dict[str, Any]:
    """Summarize language counts across the raw dataset and verify requested filter."""
    total_rows = len(df)
    if "language" not in df.columns:
        return {
            "language_column_present": False,
            "requested_language": requested_language,
            "total_raw_rows": int(total_rows),
            "filtered_rows": int(total_rows),
            "distribution": [],
        }

    lang_series = df["language"].map(
        lambda v: "<NULL>" if pd.isna(v) or not str(v).strip() else str(v).strip()
    )
    counts = lang_series.value_counts(dropna=False)
    distribution = [
        {
            "language": str(lang),
            "count": int(cnt),
            "pct": round(100.0 * cnt / total_rows, 2) if total_rows else 0.0,
        }
        for lang, cnt in counts.items()
    ]

    if requested_language.lower() == "all":
        filtered_count = total_rows
    else:
        filtered_count = int((lang_series.str.lower() == requested_language.lower()).sum())

    return {
        "language_column_present": True,
        "requested_language": requested_language,
        "total_raw_rows": int(total_rows),
        "filtered_rows": filtered_count,
        "distribution": distribution,
    }


def filter_by_language(df: pd.DataFrame, language: str) -> pd.DataFrame:
    """Filter dataframe by language code unless 'all' is requested."""
    if language.lower() == "all" or "language" not in df.columns:
        return df.copy()
    mask = df["language"].astype("string").str.strip().str.lower() == language.lower()
    return df.loc[mask.fillna(False)].copy()


def audit_missingness(df: pd.DataFrame, input_cols: tuple[str, ...]) -> dict[str, Any]:
    """Audit nulls, blank strings, and combined input availability."""
    n = len(df)
    per_column: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        non_null = series.dropna().astype(str)
        blank_count = int((non_null.str.strip() == "").sum())
        missing_total = null_count + blank_count
        per_column.append(
            {
                "column": str(col),
                "null_count": null_count,
                "null_pct": round(100.0 * null_count / n, 2) if n else 0.0,
                "blank_only_count": blank_count,
                "total_missing_or_blank": missing_total,
                "total_missing_pct": round(100.0 * missing_total / n, 2) if n else 0.0,
            }
        )

    input_availability: dict[str, Any] = {}
    if all(c in df.columns for c in ("subject", "body")):
        subj_present = _build_text_series(df, "subject") != ""
        body_present = _build_text_series(df, "body") != ""
        input_availability = {
            "both_present": int((subj_present & body_present).sum()),
            "subject_only": int((subj_present & ~body_present).sum()),
            "body_only": int((~subj_present & body_present).sum()),
            "neither_present": int((~subj_present & ~body_present).sum()),
        }
    else:
        combined_present = build_combined_text(df, input_cols) != ""
        input_availability = {
            "combined_non_empty": int(combined_present.sum()),
            "combined_empty": int((~combined_present).sum()),
        }

    return {
        "row_count": int(n),
        "per_column": per_column,
        "input_availability": input_availability,
    }


def _find_near_duplicate_stats(
    unique_texts: list[str],
    row_groups: list[list[int]],
    df: pd.DataFrame,
    *,
    primary_threshold: float,
    secondary_threshold: float,
    max_features: int,
) -> dict[str, Any]:
    """Compute exact TF-IDF cosine near-duplicate pairs and clusters over unique texts."""
    num_unique = len(unique_texts)
    if num_unique < 2:
        return {
            "unique_non_empty_texts": num_unique,
            "primary_threshold": primary_threshold,
            "secondary_threshold": secondary_threshold,
            "primary_pair_count": 0,
            "secondary_pair_count": 0,
            "primary_cluster_count": 0,
            "primary_unique_texts_in_clusters": 0,
            "primary_rows_in_clusters": 0,
            "primary_excess_rows_in_clusters": 0,
            "primary_max_cluster_size_unique": 0,
            "primary_max_cluster_size_rows": 0,
            "primary_queue_conflict_clusters": 0,
            "primary_priority_conflict_clusters": 0,
            "sample_clusters": [],
        }

    min_df = 2 if num_unique >= 200 else 1
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )
    try:
        tfidf = vectorizer.fit_transform(unique_texts)
    except ValueError:
        return {
            "unique_non_empty_texts": num_unique,
            "primary_threshold": primary_threshold,
            "secondary_threshold": secondary_threshold,
            "note": "Empty vocabulary after TF-IDF tokenization.",
            "primary_pair_count": 0,
            "secondary_pair_count": 0,
            "primary_cluster_count": 0,
            "primary_unique_texts_in_clusters": 0,
            "primary_rows_in_clusters": 0,
            "primary_excess_rows_in_clusters": 0,
            "primary_max_cluster_size_unique": 0,
            "primary_max_cluster_size_rows": 0,
            "primary_queue_conflict_clusters": 0,
            "primary_priority_conflict_clusters": 0,
            "sample_clusters": [],
        }

    low_thr = min(primary_threshold, secondary_threshold)
    chunk_size = 1000
    primary_rows_idx: list[np.ndarray] = []
    primary_cols_idx: list[np.ndarray] = []
    secondary_pair_count = 0

    for start in range(0, num_unique, chunk_size):
        end = min(start + chunk_size, num_unique)
        block = tfidf[start:end] @ tfidf[start:].T
        coo = block.tocoo()
        global_r = coo.row + start
        global_c = coo.col + start
        upper_mask = (global_c > global_r) & (coo.data >= low_thr)
        if not np.any(upper_mask):
            continue

        r_sel = global_r[upper_mask]
        c_sel = global_c[upper_mask]
        v_sel = coo.data[upper_mask]

        secondary_pair_count += int(np.sum(v_sel >= secondary_threshold))
        prim_mask = v_sel >= primary_threshold
        if np.any(prim_mask):
            primary_rows_idx.append(r_sel[prim_mask])
            primary_cols_idx.append(c_sel[prim_mask])

    if not primary_rows_idx:
        return {
            "unique_non_empty_texts": num_unique,
            "primary_threshold": primary_threshold,
            "secondary_threshold": secondary_threshold,
            "primary_pair_count": 0,
            "secondary_pair_count": int(secondary_pair_count),
            "primary_cluster_count": 0,
            "primary_unique_texts_in_clusters": 0,
            "primary_rows_in_clusters": 0,
            "primary_excess_rows_in_clusters": 0,
            "primary_max_cluster_size_unique": 0,
            "primary_max_cluster_size_rows": 0,
            "primary_queue_conflict_clusters": 0,
            "primary_priority_conflict_clusters": 0,
            "sample_clusters": [],
        }

    all_r = np.concatenate(primary_rows_idx)
    all_c = np.concatenate(primary_cols_idx)
    primary_pair_count = int(len(all_r))

    adj_r = np.concatenate([all_r, all_c])
    adj_c = np.concatenate([all_c, all_r])
    adj = csr_matrix(
        (np.ones(len(adj_r), dtype=np.int8), (adj_r, adj_c)),
        shape=(num_unique, num_unique),
    )
    _, labels = connected_components(csgraph=adj, directed=False, return_labels=True)

    cluster_members: dict[int, list[int]] = {}
    for uid, cid in enumerate(labels):
        cluster_members.setdefault(int(cid), []).append(uid)

    nontrivial = [members for members in cluster_members.values() if len(members) >= 2]
    nontrivial.sort(key=lambda m: sum(len(row_groups[u]) for u in m), reverse=True)

    rows_in_clusters = 0
    excess_rows = 0
    max_unique = 0
    max_rows = 0
    queue_conflicts = 0
    priority_conflicts = 0
    sample_clusters: list[dict[str, Any]] = []

    has_queue = "queue" in df.columns
    has_priority = "priority" in df.columns

    for members in nontrivial:
        orig_indices = [idx for u in members for idx in row_groups[u]]
        row_cnt = len(orig_indices)
        rows_in_clusters += row_cnt
        excess_rows += row_cnt - 1
        max_unique = max(max_unique, len(members))
        max_rows = max(max_rows, row_cnt)

        q_vals = (
            sorted({str(v) for v in df.iloc[orig_indices]["queue"].dropna().unique()})
            if has_queue
            else []
        )
        p_vals = (
            sorted({str(v) for v in df.iloc[orig_indices]["priority"].dropna().unique()})
            if has_priority
            else []
        )
        if len(q_vals) > 1:
            queue_conflicts += 1
        if len(p_vals) > 1:
            priority_conflicts += 1

        if len(sample_clusters) < 5:
            sample_clusters.append(
                {
                    "unique_texts": len(members),
                    "total_rows": row_cnt,
                    "distinct_queues": q_vals,
                    "distinct_priorities": p_vals,
                    "snippet_a": _preview_snippet(unique_texts[members[0]]),
                    "snippet_b": _preview_snippet(unique_texts[members[1]]),
                }
            )

    return {
        "unique_non_empty_texts": num_unique,
        "primary_threshold": primary_threshold,
        "secondary_threshold": secondary_threshold,
        "primary_pair_count": primary_pair_count,
        "secondary_pair_count": int(secondary_pair_count),
        "primary_cluster_count": len(nontrivial),
        "primary_unique_texts_in_clusters": int(sum(len(m) for m in nontrivial)),
        "primary_rows_in_clusters": int(rows_in_clusters),
        "primary_excess_rows_in_clusters": int(excess_rows),
        "primary_max_cluster_size_unique": int(max_unique),
        "primary_max_cluster_size_rows": int(max_rows),
        "primary_queue_conflict_clusters": int(queue_conflicts),
        "primary_priority_conflict_clusters": int(priority_conflicts),
        "sample_clusters": sample_clusters,
    }


def audit_duplicates(
    df: pd.DataFrame,
    audit_cfg: AuditConfig,
) -> dict[str, Any]:
    """Audit full-row duplicates, exact normalized text duplicates, and near-duplicates."""
    n = len(df)
    full_row_dup_rows = int(df.duplicated(keep=False).sum())
    full_row_excess = int(df.duplicated(keep="first").sum())

    work_df = df.reset_index(drop=True)
    subj_norm = _build_text_series(work_df, "subject").str.lower()
    body_norm = _build_text_series(work_df, "body").str.lower()
    if "subject" in work_df.columns or "body" in work_df.columns:
        combined_norm = (
            (subj_norm + " " + body_norm)
            .str.replace(_WHITESPACE_RE, " ", regex=True)
            .str.strip()
        )
        exact_keys = subj_norm + "\n" + body_norm
    else:
        combined_norm = build_combined_text(work_df, audit_cfg.candidate_input_columns).str.lower()
        exact_keys = combined_norm

    non_empty_mask = combined_norm != ""
    key_groups: dict[str, list[int]] = {}
    for pos, (key, is_non_empty) in enumerate(
        zip(exact_keys.tolist(), non_empty_mask.tolist(), strict=True)
    ):
        if is_non_empty:
            key_groups.setdefault(key, []).append(pos)

    dup_groups = [idxs for idxs in key_groups.values() if len(idxs) > 1]
    exact_text_dup_rows = int(sum(len(g) for g in dup_groups))
    exact_text_excess = int(sum(len(g) - 1 for g in dup_groups))

    queue_conflict_groups = 0
    priority_conflict_groups = 0
    conflict_rows = 0
    conflict_examples: list[dict[str, Any]] = []

    has_queue = "queue" in work_df.columns
    has_priority = "priority" in work_df.columns

    for idxs in dup_groups:
        q_vals = (
            sorted({str(v) for v in work_df.iloc[idxs]["queue"].dropna().unique()})
            if has_queue
            else []
        )
        p_vals = (
            sorted({str(v) for v in work_df.iloc[idxs]["priority"].dropna().unique()})
            if has_priority
            else []
        )
        q_conf = len(q_vals) > 1
        p_conf = len(p_vals) > 1
        if q_conf:
            queue_conflict_groups += 1
        if p_conf:
            priority_conflict_groups += 1
        if q_conf or p_conf:
            conflict_rows += len(idxs)
            if len(conflict_examples) < 5:
                conflict_examples.append(
                    {
                        "occurrences": len(idxs),
                        "queues": q_vals,
                        "priorities": p_vals,
                        "snippet": _preview_snippet(combined_norm.iloc[idxs[0]]),
                    }
                )

    unique_map: dict[str, list[int]] = {}
    for pos, (text, is_non_empty) in enumerate(
        zip(combined_norm.tolist(), non_empty_mask.tolist(), strict=True)
    ):
        if is_non_empty:
            unique_map.setdefault(text, []).append(pos)

    unique_texts = list(unique_map.keys())
    row_groups = list(unique_map.values())

    near_dup_stats = _find_near_duplicate_stats(
        unique_texts,
        row_groups,
        work_df,
        primary_threshold=audit_cfg.near_duplicate_threshold,
        secondary_threshold=audit_cfg.near_duplicate_secondary_threshold,
        max_features=audit_cfg.near_duplicate_max_features,
    )

    return {
        "row_count": int(n),
        "full_row_duplicates": {
            "rows_in_duplicate_groups": full_row_dup_rows,
            "excess_duplicate_rows": full_row_excess,
        },
        "exact_text_duplicates": {
            "non_empty_rows": int(non_empty_mask.sum()),
            "unique_texts": len(unique_texts),
            "duplicate_groups": len(dup_groups),
            "rows_in_duplicate_groups": exact_text_dup_rows,
            "excess_duplicate_rows": exact_text_excess,
            "excess_pct_of_rows": round(100.0 * exact_text_excess / n, 2) if n else 0.0,
            "queue_conflict_groups": queue_conflict_groups,
            "priority_conflict_groups": priority_conflict_groups,
            "rows_in_conflicting_exact_groups": conflict_rows,
            "sample_conflicts": conflict_examples,
        },
        "near_duplicates": near_dup_stats,
    }


def _summarize_categorical_column(df: pd.DataFrame, col: str) -> dict[str, Any]:
    """Compute value counts, imbalance ratio, and rare-class indicators for one column."""
    if col not in df.columns:
        return {"present": False}

    n = len(df)
    null_count = int(df[col].isna().sum())
    non_null = df[col].dropna().astype(str).str.strip()
    counts = non_null.value_counts()

    classes = [
        {
            "label": str(label),
            "count": int(cnt),
            "pct_of_rows": round(100.0 * cnt / n, 2) if n else 0.0,
            "pct_of_non_null": round(100.0 * cnt / len(non_null), 2) if len(non_null) else 0.0,
        }
        for label, cnt in counts.items()
    ]

    max_cnt = int(counts.iloc[0]) if len(counts) > 0 else 0
    min_cnt = int(counts.iloc[-1]) if len(counts) > 0 else 0
    imbalance_ratio = round(max_cnt / min_cnt, 2) if min_cnt > 0 else None
    rare_classes_lt_1pct = [c["label"] for c in classes if c["pct_of_non_null"] < 1.0]
    rare_classes_lt_100 = [c["label"] for c in classes if c["count"] < 100]

    return {
        "present": True,
        "non_null_count": int(len(non_null)),
        "null_count": null_count,
        "num_classes": int(len(counts)),
        "max_class_count": max_cnt,
        "min_class_count": min_cnt,
        "imbalance_ratio": imbalance_ratio,
        "rare_classes_lt_1pct": rare_classes_lt_1pct,
        "rare_classes_lt_100_rows": rare_classes_lt_100,
        "classes": classes,
    }


def _audit_tags(df: pd.DataFrame) -> dict[str, Any]:
    """Audit tag_1..tag_N columns for fill rate, cardinality, and top tags."""
    tag_cols = [c for c in df.columns if re.fullmatch(r"tag_\d+", str(c))]
    if not tag_cols:
        return {"present": False, "tag_columns": []}

    n = len(df)
    slot_fill_rates = {
        col: {
            "non_null": int(df[col].notna().sum()),
            "pct": round(100.0 * int(df[col].notna().sum()) / n, 2) if n else 0.0,
        }
        for col in tag_cols
    }

    tag_counter: Counter[str] = Counter()
    tags_per_row = pd.Series(0, index=df.index, dtype="int64")
    for col in tag_cols:
        non_null = df[col].dropna().astype(str).str.strip()
        non_empty = non_null[non_null != ""]
        tag_counter.update(non_empty.tolist())
        tags_per_row = tags_per_row + df[col].notna().astype("int64")

    return {
        "present": True,
        "tag_columns": tag_cols,
        "slot_fill_rates": slot_fill_rates,
        "unique_tags": len(tag_counter),
        "avg_tags_per_row": round(float(tags_per_row.mean()), 2) if n else 0.0,
        "rows_with_zero_tags": int((tags_per_row == 0).sum()),
        "top_20_tags": [{"tag": t, "count": c} for t, c in tag_counter.most_common(20)],
    }


def audit_labels(df: pd.DataFrame) -> dict[str, Any]:
    """Audit target distributions, priority completeness, queue x priority matrix, and tags."""
    queue_summary = _summarize_categorical_column(df, "queue")
    priority_summary = _summarize_categorical_column(df, "priority")
    type_summary = _summarize_categorical_column(df, "type")

    priority_labels = [c["label"].lower() for c in priority_summary.get("classes", [])]
    has_critical_priority = any("critical" in lbl for lbl in priority_labels)

    crosstab_summary: dict[str, Any] = {"available": False}
    if "queue" in df.columns and "priority" in df.columns:
        sub = df[["queue", "priority"]].dropna()
        if len(sub) > 0:
            ct = pd.crosstab(sub["queue"].astype(str), sub["priority"].astype(str))
            zero_cells = int((ct == 0).sum().sum())
            small_cells_lt_10 = int((ct < 10).sum().sum())
            rows_pct = ct.div(ct.sum(axis=1), axis=0).mul(100.0).round(1)
            crosstab_summary = {
                "available": True,
                "min_cell_count": int(ct.to_numpy().min()),
                "zero_cells": zero_cells,
                "cells_lt_10_rows": small_cells_lt_10,
                "counts": ct.to_dict(orient="index"),
                "row_pct": rows_pct.to_dict(orient="index"),
            }

    return {
        "queue": queue_summary,
        "priority": priority_summary,
        "priority_has_critical_class": has_critical_priority,
        "type": type_summary,
        "queue_x_priority": crosstab_summary,
        "tags": _audit_tags(df),
    }


def _length_stats(lengths: pd.Series) -> dict[str, Any]:
    """Compute quantiles and mean for a numeric series."""
    if len(lengths) == 0:
        return {}
    arr = lengths.to_numpy(dtype=np.float64)
    return {
        "min": int(np.min(arr)),
        "p25": round(float(np.percentile(arr, 25)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(np.max(arr)),
        "mean": round(float(np.mean(arr)), 1),
    }


def audit_text_lengths(df: pd.DataFrame, audit_cfg: AuditConfig) -> dict[str, Any]:
    """Audit character, word, and approximate token lengths for truncation choices."""
    fields: dict[str, pd.Series] = {}
    for col in ("subject", "body", "answer"):
        if col in df.columns:
            fields[col] = _build_text_series(df, col)
    fields["combined_subject_body"] = build_combined_text(df, audit_cfg.candidate_input_columns)

    summary: dict[str, Any] = {}
    for name, series in fields.items():
        char_lens = series.str.len()
        word_lens = series.str.split().str.len()
        summary[name] = {
            "empty_count": int((series == "").sum()),
            "char_length": _length_stats(char_lens),
            "word_count": _length_stats(word_lens),
        }

    combined_words = fields["combined_subject_body"].str.split().str.len()
    approx_tokens = combined_words * audit_cfg.token_approximation_factor
    n = len(df)
    truncation_rates = {}
    for limit in (128, 256, 384, 512):
        exceed = int((approx_tokens > limit).sum())
        truncation_rates[f"gt_{limit}_approx_tokens"] = {
            "count": exceed,
            "pct": round(100.0 * exceed / n, 2) if n else 0.0,
        }

    summary["token_approximation_factor"] = audit_cfg.token_approximation_factor
    summary["combined_truncation_estimates"] = truncation_rates
    return summary


def audit_leakage_and_patterns(df: pd.DataFrame, audit_cfg: AuditConfig) -> dict[str, Any]:
    """Audit post-resolution leakage columns, queue name mentions, placeholders, and PII."""
    n = len(df)
    combined_raw = build_combined_text(df, audit_cfg.candidate_input_columns)
    combined_lower = combined_raw.str.lower()

    # 1. Suspected leakage columns (e.g., answer)
    leakage_cols_info: dict[str, Any] = {}
    for col in audit_cfg.suspected_leakage_columns:
        if col not in df.columns:
            leakage_cols_info[col] = {"present": False}
            continue
        ans_series = _build_text_series(df, col)
        non_empty = int((ans_series != "").sum())
        leakage_cols_info[col] = {
            "present": True,
            "non_empty_count": non_empty,
            "non_empty_pct": round(100.0 * non_empty / n, 2) if n else 0.0,
            "must_exclude_from_inputs": True,
            "reason": "Post-resolution agent response; unavailable at ticket creation time.",
        }

    # 2. Version column inspection
    version_info: dict[str, Any] = {"present": "version" in df.columns}
    if "version" in df.columns:
        v_counts = df["version"].dropna().astype(str).value_counts().head(10).to_dict()
        version_info["top_values"] = {str(k): int(v) for k, v in v_counts.items()}

    # 3. Literal queue-name leakage inside subject + body
    queue_mention_count = 0
    queue_mention_by_class: dict[str, dict[str, Any]] = {}
    if "queue" in df.columns:
        for q_val, group_idx in df.groupby("queue", dropna=True).groups.items():
            q_str = str(q_val).strip()
            q_lower = q_str.lower()
            texts = combined_lower.loc[group_idx]
            hits = int(texts.str.contains(re.escape(q_lower), regex=True).sum())
            queue_mention_count += hits
            queue_mention_by_class[q_str] = {
                "total": int(len(texts)),
                "exact_queue_name_in_text": hits,
                "pct": round(100.0 * hits / len(texts), 2) if len(texts) else 0.0,
            }

    # 4. Placeholder/template artifacts in subject + body
    placeholder_counter: Counter[str] = Counter()
    rows_with_placeholders = 0
    for text in combined_raw.tolist():
        matches = _PLACEHOLDER_RE.findall(text)
        if matches:
            rows_with_placeholders += 1
            placeholder_counter.update(m.lower() for m in matches)

    # 5. Regex PII-like pattern prevalence
    pii_counts: dict[str, dict[str, Any]] = {}
    for pii_name, pattern in _PII_PATTERNS.items():
        hits = int(combined_raw.str.contains(pattern, regex=True).sum())
        pii_counts[pii_name] = {
            "matching_rows": hits,
            "pct": round(100.0 * hits / n, 2) if n else 0.0,
        }

    return {
        "suspected_leakage_columns": leakage_cols_info,
        "version_column": version_info,
        "literal_queue_name_in_input_text": {
            "total_matching_rows": int(queue_mention_count),
            "pct": round(100.0 * queue_mention_count / n, 2) if n else 0.0,
            "by_queue": queue_mention_by_class,
        },
        "template_placeholders": {
            "rows_with_placeholders": rows_with_placeholders,
            "pct": round(100.0 * rows_with_placeholders / n, 2) if n else 0.0,
            "unique_placeholders": len(placeholder_counter),
            "top_15_placeholders": [
                {"token": tok, "count": cnt} for tok, cnt in placeholder_counter.most_common(15)
            ],
        },
        "pii_pattern_prevalence": pii_counts,
    }


def build_audit_recommendations(report: dict[str, Any]) -> dict[str, Any]:
    """Synthesize concrete, honest modeling and splitting warnings from audit findings."""
    findings: list[str] = []
    warnings: list[str] = []

    prov = report["provenance"]
    langs = report["languages"]
    dups = report["duplicates"]
    labels = report["labels"]
    lengths = report["text_lengths"]
    leakage = report["leakage_and_patterns"]

    if not prov["has_timestamps"]:
        findings.append(
            "No timestamp or SLA breach columns exist; SLA risk must remain rule-based."
        )

    if not labels.get("priority_has_critical_class", False):
        p_classes = [c["label"] for c in labels.get("priority", {}).get("classes", [])]
        findings.append(
            f"Priority labels observed: {p_classes}. No 'critical' priority class exists; "
            "high-priority recall will be our top severity metric."
        )

    exact_excess = dups["exact_text_duplicates"]["excess_duplicate_rows"]
    near_rows = dups["near_duplicates"]["primary_rows_in_clusters"]
    q_conf = dups["exact_text_duplicates"]["queue_conflict_groups"]
    p_conf = dups["exact_text_duplicates"]["priority_conflict_groups"]
    if exact_excess > 0 or near_rows > 0:
        warnings.append(
            f"Detected {exact_excess} excess exact-duplicate text rows and "
            f"{near_rows} rows in TF-IDF near-duplicate clusters (threshold >= "
            f"{dups['near_duplicates']['primary_threshold']}). Deduplicate exact texts and use "
            "group-aware stratified splitting by near-duplicate cluster to avoid leakage."
        )
    if q_conf > 0 or p_conf > 0:
        warnings.append(
            f"Exact-duplicate texts have conflicting labels ({q_conf} queue conflict groups, "
            f"{p_conf} priority conflict groups). Resolve policy before locking splits."
        )

    q_info = labels.get("queue", {})
    if q_info.get("present") and q_info.get("imbalance_ratio"):
        findings.append(
            f"Queue has {q_info['num_classes']} classes with imbalance ratio "
            f"{q_info['imbalance_ratio']}x (min count: {q_info['min_class_count']}, "
            f"max count: {q_info['max_class_count']}). Macro-F1 and per-class recall are essential."
        )

    trunc = lengths.get("combined_truncation_estimates", {})
    gt_256 = trunc.get("gt_256_approx_tokens", {}).get("pct", 0.0)
    gt_512 = trunc.get("gt_512_approx_tokens", {}).get("pct", 0.0)
    findings.append(
        f"Combined subject+body exceeds ~256 tokens for {gt_256}% of rows and "
        f"~512 tokens for {gt_512}% of rows."
    )

    if leakage["suspected_leakage_columns"].get("answer", {}).get("present"):
        findings.append(
            "Column `answer` must be strictly excluded from training and inference inputs."
        )

    ph_pct = leakage["template_placeholders"]["pct"]
    if ph_pct > 5.0:
        warnings.append(
            f"{ph_pct}% of tickets contain template/placeholder tokens (e.g. `<name>`), "
            "confirming synthetic/redacted templates — report honestly as a portfolio dataset."
        )

    if langs.get("language_column_present"):
        findings.append(
            f"Audited slice '{langs['requested_language']}' has {langs['filtered_rows']} of "
            f"{langs['total_raw_rows']} raw rows."
        )

    return {
        "key_findings": findings,
        "risks_and_warnings": warnings,
        "recommended_input_columns": ["subject", "body"],
        "recommended_excluded_columns": [
            "answer",
            "version",
            "tag_1..tag_8 (unless verified available at intake)",
        ],
        "recommended_split_strategy": (
            "Deduplicate exact (subject, body) conflicts first, then apply group-aware "
            "stratified split (StratifiedGroupKFold / grouped holdout) by near-duplicate cluster."
        ),
    }


def run_dataset_audit(
    csv_path: Path,
    *,
    dataset_cfg: DatasetConfig,
    audit_cfg: AuditConfig,
    language: str = "en",
) -> dict[str, Any]:
    """Run the complete dataset audit and return a structured dictionary report."""
    raw_df = load_tickets_dataframe(csv_path)
    provenance = audit_schema_and_provenance(
        raw_df,
        csv_path=csv_path,
        dataset_cfg=dataset_cfg,
    )
    languages = audit_languages(raw_df, requested_language=language)
    sliced_df = filter_by_language(raw_df, language=language)

    missingness = audit_missingness(sliced_df, audit_cfg.candidate_input_columns)
    duplicates = audit_duplicates(sliced_df, audit_cfg)
    labels = audit_labels(sliced_df)
    text_lengths = audit_text_lengths(sliced_df, audit_cfg)
    leakage = audit_leakage_and_patterns(sliced_df, audit_cfg)

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "audit_language": language,
        "provenance": provenance,
        "languages": languages,
        "missingness": missingness,
        "duplicates": duplicates,
        "labels": labels,
        "text_lengths": text_lengths,
        "leakage_and_patterns": leakage,
    }
    report["recommendations"] = build_audit_recommendations(report)
    return report


def render_audit_markdown(report: dict[str, Any]) -> str:
    """Format the structured audit report into readable Markdown."""
    prov = report["provenance"]
    langs = report["languages"]
    miss = report["missingness"]
    dups = report["duplicates"]
    labels = report["labels"]
    lengths = report["text_lengths"]
    leakage = report["leakage_and_patterns"]
    recs = report["recommendations"]

    lines: list[str] = [
        f"# Dataset Audit Report (`language={report['audit_language']}`)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Dataset:** `{prov['repo_id']}` / `{prov['filename']}`",
        f"- **License:** `{prov['license']}` — {prov['attribution']}",
        f"- **SHA-256:** `{prov['sha256']}`",
        (
            f"- **File Size:** {prov['size_mb']} MB | "
            f"**Raw Rows:** {prov['raw_row_count']:,} | "
            f"**Audited Slice Rows:** {miss['row_count']:,}"
        ),
        (
            f"- **Timestamp / SLA Columns:** "
            f"`{prov['timestamp_or_sla_columns_found']}` -> {prov['sla_note']}"
        ),
        "",
        "## 1. Language Distribution (Full Raw File)",
        "",
        "| Language | Rows | Share (%) |",
        "|---|---:|---:|",
    ]
    for item in langs.get("distribution", []):
        lines.append(f"| `{item['language']}` | {item['count']:,} | {item['pct']:.2f}% |")

    lines.extend(
        [
            "",
            f"## 2. Missingness & Input Availability (`language={report['audit_language']}`)",
            "",
            "| Column | Nulls | Null % | Blank-Only | Total Missing % |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for col in miss["per_column"]:
        lines.append(
            f"| `{col['column']}` | {col['null_count']:,} | {col['null_pct']:.2f}% | "
            f"{col['blank_only_count']:,} | {col['total_missing_pct']:.2f}% |"
        )

    avail = miss.get("input_availability", {})
    lines.extend(
        [
            "",
            "**Input availability (`subject`, `body`):** "
            + ", ".join(f"`{k}`={v:,}" for k, v in avail.items()),
            "",
            "## 3. Exact & Near-Duplicate Analysis",
            "",
        ]
    )
    ex = dups["exact_text_duplicates"]
    nd = dups["near_duplicates"]
    full_dup_rows = dups["full_row_duplicates"]["rows_in_duplicate_groups"]
    full_dup_excess = dups["full_row_duplicates"]["excess_duplicate_rows"]
    lines.extend(
        [
            (
                f"- **Full-row exact duplicates:** {full_dup_rows:,} rows "
                f"({full_dup_excess:,} excess)"
            ),
            (
                f"- **Exact normalized `(subject, body)` duplicates:** "
                f"{ex['duplicate_groups']:,} groups covering "
                f"{ex['rows_in_duplicate_groups']:,} rows ({ex['excess_duplicate_rows']:,} "
                f"excess, {ex['excess_pct_of_rows']:.2f}%)"
            ),
            (
                f"- **Exact duplicate label conflicts:** "
                f"{ex['queue_conflict_groups']:,} queue-conflict groups, "
                f"{ex['priority_conflict_groups']:,} priority-conflict groups "
                f"({ex['rows_in_conflicting_exact_groups']:,} rows impacted)"
            ),
            f"- **Unique normalized texts:** {nd['unique_non_empty_texts']:,}",
            (
                f"- **Near-duplicate pairs (TF-IDF cosine >= {nd['primary_threshold']}):** "
                f"{nd['primary_pair_count']:,} pairs "
                f"(>= {nd['secondary_threshold']}: {nd['secondary_pair_count']:,} pairs)"
            ),
            (
                f"- **Near-duplicate clusters (>= {nd['primary_threshold']}):** "
                f"{nd['primary_cluster_count']:,} clusters covering "
                f"{nd['primary_unique_texts_in_clusters']:,} unique texts / "
                f"{nd['primary_rows_in_clusters']:,} rows "
                f"({nd['primary_excess_rows_in_clusters']:,} excess rows; "
                f"max cluster={nd['primary_max_cluster_size_rows']} rows)"
            ),
            (
                f"- **Near-duplicate cluster label conflicts:** "
                f"{nd['primary_queue_conflict_clusters']:,} queue-conflict clusters, "
                f"{nd['primary_priority_conflict_clusters']:,} priority-conflict clusters"
            ),
            "",
            "## 4. Target Label Distributions",
            "",
        ]
    )

    for target_name in ("queue", "priority", "type"):
        t_info = labels.get(target_name, {})
        if not t_info.get("present"):
            continue
        lines.extend(
            [
                (
                    f"### `{target_name}` ({t_info['num_classes']} classes, "
                    f"imbalance ratio={t_info['imbalance_ratio']}x, "
                    f"nulls={t_info['null_count']:,})"
                ),
                "",
                "| Label | Count | % of Rows |",
                "|---|---:|---:|",
            ]
        )
        for cls in t_info["classes"]:
            lines.append(f"| `{cls['label']}` | {cls['count']:,} | {cls['pct_of_rows']:.2f}% |")
        lines.append("")

    lines.append(
        f"- **Critical priority class present?** `{labels.get('priority_has_critical_class')}`"
    )
    ct_info = labels.get("queue_x_priority", {})
    if ct_info.get("available"):
        lines.append(
            f"- **`queue x priority` cross-tab:** min cell count={ct_info['min_cell_count']}, "
            f"zero cells={ct_info['zero_cells']}, cells < 10 rows={ct_info['cells_lt_10_rows']}"
        )

    tags_info = labels.get("tags", {})
    if tags_info.get("present"):
        lines.append(
            f"- **Tags (`{len(tags_info['tag_columns'])}` columns):** "
            f"{tags_info['unique_tags']:,} unique tags, "
            f"avg {tags_info['avg_tags_per_row']} tags/row, "
            f"{tags_info['rows_with_zero_tags']:,} rows with 0 tags"
        )

    lines.extend(["", "## 5. Text Length & Truncation Analysis", ""])
    lines.extend(
        [
            "| Field | Empty | Words Min | P50 | P90 | P95 | P99 | Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for field_name in ("subject", "body", "combined_subject_body", "answer"):
        f_stats = lengths.get(field_name)
        if not f_stats:
            continue
        w = f_stats["word_count"]
        lines.append(
            f"| `{field_name}` | {f_stats['empty_count']:,} | {w.get('min', 0)} | "
            f"{w.get('p50', 0)} | {w.get('p90', 0)} | {w.get('p95', 0)} | "
            f"{w.get('p99', 0)} | {w.get('max', 0)} |"
        )

    lines.append("")
    lines.append(
        f"**Approximate token truncation (`words * {lengths['token_approximation_factor']}` "
        "on `subject + body`):** "
        + ", ".join(
            f"`{k}`={v['count']:,} ({v['pct']:.2f}%)"
            for k, v in lengths.get("combined_truncation_estimates", {}).items()
        )
    )

    lines.extend(["", "## 6. Leakage, Templates & PII Pattern Prevalence", ""])
    ans_info = leakage["suspected_leakage_columns"].get("answer", {})
    if ans_info.get("present"):
        lines.append(
            f"- **`answer` column:** {ans_info['non_empty_count']:,} non-empty rows "
            f"({ans_info['non_empty_pct']:.2f}%) — "
            "**MUST exclude from inputs** (post-resolution leakage)."
        )
    q_leak = leakage["literal_queue_name_in_input_text"]
    lines.append(
        f"- **Literal `queue` name mentioned in `subject + body`:** "
        f"{q_leak['total_matching_rows']:,} rows ({q_leak['pct']:.2f}%)"
    )
    ph = leakage["template_placeholders"]
    top_ph = ", ".join(f"`{p['token']}` ({p['count']:,})" for p in ph["top_15_placeholders"][:8])
    lines.append(
        f"- **Template placeholders (`<...>` / `{{{{...}}}}`):** "
        f"{ph['rows_with_placeholders']:,} rows ({ph['pct']:.2f}%), "
        f"{ph['unique_placeholders']} unique tokens. Top: {top_ph or 'none'}"
    )
    lines.append(
        "- **Regex PII-like patterns in `subject + body`:** "
        + ", ".join(
            f"`{name}`={info['matching_rows']:,} ({info['pct']:.2f}%)"
            for name, info in leakage["pii_pattern_prevalence"].items()
        )
    )

    lines.extend(["", "## 7. Key Findings & Split Recommendations", ""])
    for item in recs["key_findings"]:
        lines.append(f"- {item}")
    if recs["risks_and_warnings"]:
        lines.append("")
        lines.append("### Risks & Warnings")
        for warn in recs["risks_and_warnings"]:
            lines.append(f"- **Warning:** {warn}")
    lines.extend(
        [
            "",
            f"- **Recommended input columns:** `{recs['recommended_input_columns']}`",
            f"- **Recommended excluded columns:** `{recs['recommended_excluded_columns']}`",
            f"- **Recommended split strategy:** {recs['recommended_split_strategy']}",
            "",
        ]
    )
    return "\n".join(lines)


def save_audit_reports(
    report: dict[str, Any],
    output_dir: Path,
    *,
    tag: str,
    docs_report_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write JSON and Markdown audit reports to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"audit_{tag}.json"
    md_path = output_dir / f"audit_{tag}.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    markdown = render_audit_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")

    if docs_report_path is not None:
        docs_report_path.parent.mkdir(parents=True, exist_ok=True)
        docs_report_path.write_text(markdown, encoding="utf-8")

    return json_path, md_path
