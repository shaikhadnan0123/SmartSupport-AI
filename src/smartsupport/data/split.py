"""Group-aware stratified splitting for SmartSupport AI.

Groups TF-IDF near-duplicate tickets together before splitting with StratifiedGroupKFold
so paraphrases/templates cannot leak across train, validation, and test sets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from smartsupport.config import AuditConfig, DatasetConfig
from smartsupport.data.audit import filter_by_language, load_tickets_dataframe, normalize_text
from smartsupport.data.download import compute_sha256
from smartsupport.data.preprocess import build_model_input_series, clean_ticket_field


@dataclass(frozen=True)
class SplitResult:
    """Container for locked train, validation, and test dataframes plus metadata."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    manifest: dict[str, Any]


def assign_near_duplicate_clusters(
    texts: list[str],
    *,
    threshold: float = 0.90,
    max_features: int = 50000,
) -> np.ndarray:
    """Assign each row a cluster ID linking exact and TF-IDF near-duplicate texts."""
    n = len(texts)
    if n == 0:
        return np.array([], dtype=np.int64)
    if n == 1:
        return np.array([0], dtype=np.int64)

    norm_texts = [normalize_text(t).lower() for t in texts]
    unique_map: dict[str, list[int]] = {}
    for idx, txt in enumerate(norm_texts):
        unique_map.setdefault(txt, []).append(idx)

    unique_list = list(unique_map.keys())
    num_unique = len(unique_list)
    if num_unique == 1:
        return np.zeros(n, dtype=np.int64)

    min_df = 2 if num_unique >= 200 else 1
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )
    try:
        tfidf = vectorizer.fit_transform(unique_list)
    except ValueError:
        cluster_ids = np.zeros(n, dtype=np.int64)
        for uid, orig_idxs in enumerate(unique_map.values()):
            cluster_ids[orig_idxs] = uid
        return cluster_ids

    chunk_size = 1000
    rows_idx: list[np.ndarray] = []
    cols_idx: list[np.ndarray] = []
    for start in range(0, num_unique, chunk_size):
        end = min(start + chunk_size, num_unique)
        block = tfidf[start:end] @ tfidf[start:].T
        coo = block.tocoo()
        global_r = coo.row + start
        global_c = coo.col + start
        mask = (global_c > global_r) & (coo.data >= threshold)
        if np.any(mask):
            rows_idx.append(global_r[mask])
            cols_idx.append(global_c[mask])

    if not rows_idx:
        unique_labels = np.arange(num_unique, dtype=np.int64)
    else:
        all_r = np.concatenate(rows_idx)
        all_c = np.concatenate(cols_idx)
        adj_r = np.concatenate([all_r, all_c])
        adj_c = np.concatenate([all_c, all_r])
        adj = csr_matrix(
            (np.ones(len(adj_r), dtype=np.int8), (adj_r, adj_c)),
            shape=(num_unique, num_unique),
        )
        _, unique_labels = connected_components(csgraph=adj, directed=False, return_labels=True)

    cluster_ids = np.zeros(n, dtype=np.int64)
    for uid, orig_idxs in enumerate(unique_map.values()):
        cluster_ids[orig_idxs] = int(unique_labels[uid])
    return cluster_ids


def create_locked_splits(
    raw_df: pd.DataFrame,
    *,
    language: str = "en",
    near_dup_threshold: float = 0.90,
    max_features: int = 50000,
    n_splits: int = 7,
    random_state: int = 42,
    dataset_sha256: str | None = None,
) -> SplitResult:
    """Create leakage-free, group-aware stratified train/val/test splits.

    With n_splits=7 (~71.4% train / ~14.3% val / ~14.3% test), fold 0 is test,
    fold 1 is val, and folds 2..n_splits-1 form train.
    """
    if n_splits < 3:
        raise ValueError("n_splits must be >= 3 to form train, val, and test splits.")

    sliced = filter_by_language(raw_df, language=language).reset_index(drop=True)
    required_cols = ("body", "queue", "priority")
    for col in required_cols:
        if col not in sliced.columns:
            raise ValueError(f"Required column '{col}' missing from dataset.")

    # Drop rows with missing targets or empty intake text.
    sliced["subject_clean"] = (
        sliced["subject"].map(clean_ticket_field)
        if "subject" in sliced.columns
        else ""
    )
    sliced["body_clean"] = sliced["body"].map(clean_ticket_field)
    sliced["text"] = build_model_input_series(sliced)
    valid_mask = (
        (sliced["text"].str.strip() != "")
        & sliced["queue"].notna()
        & sliced["priority"].notna()
    )
    clean_df = sliced.loc[valid_mask].reset_index(drop=True)

    # Deduplicate exact normalized (subject_clean, body_clean) pairs if any exist.
    dedup_key = (
        clean_df["subject_clean"].str.lower() + "\n" + clean_df["body_clean"].str.lower()
    )
    before_dedup = len(clean_df)
    clean_df = clean_df.loc[~dedup_key.duplicated(keep="first")].reset_index(drop=True)
    dedup_removed = before_dedup - len(clean_df)

    # Assign stable cluster IDs for near-duplicate group stratification.
    raw_texts = (clean_df["subject_clean"] + " " + clean_df["body_clean"]).str.strip().tolist()
    cluster_ids = assign_near_duplicate_clusters(
        raw_texts,
        threshold=near_dup_threshold,
        max_features=max_features,
    )
    clean_df["cluster_id"] = cluster_ids
    clean_df["ticket_id"] = [f"{language}_{i:06d}" for i in range(len(clean_df))]

    strata = (clean_df["queue"].astype(str) + "__" + clean_df["priority"].astype(str)).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_assignments = np.full(len(clean_df), -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(clean_df, strata, groups=cluster_ids)):
        fold_assignments[val_idx] = fold_idx

    clean_df["split"] = np.where(
        fold_assignments == 0,
        "test",
        np.where(fold_assignments == 1, "val", "train"),
    )

    keep_columns = [
        "ticket_id",
        "subject_clean",
        "body_clean",
        "text",
        "queue",
        "priority",
        "language",
        "cluster_id",
        "split",
    ]
    if "type" in clean_df.columns:
        keep_columns.append("type")

    final_df = clean_df[keep_columns].copy()
    train_df = final_df[final_df["split"] == "train"].reset_index(drop=True)
    val_df = final_df[final_df["split"] == "val"].reset_index(drop=True)
    test_df = final_df[final_df["split"] == "test"].reset_index(drop=True)

    verify_split_integrity(train_df, val_df, test_df)

    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "language": language,
        "dataset_sha256": dataset_sha256,
        "near_duplicate_threshold": near_dup_threshold,
        "n_splits": n_splits,
        "random_state": random_state,
        "rows_after_language_filter": int(len(sliced)),
        "exact_duplicates_removed": int(dedup_removed),
        "total_locked_rows": int(len(final_df)),
        "unique_clusters": int(final_df["cluster_id"].nunique()),
        "splits": {
            name: _summarize_split(sub_df)
            for name, sub_df in (("train", train_df), ("val", val_df), ("test", test_df))
        },
        "excluded_leakage_columns": ["answer", "version", "tag_1..tag_8", "type (metadata only)"],
        "model_input_column": "text",
    }
    return SplitResult(train_df=train_df, val_df=val_df, test_df=test_df, manifest=manifest)


def _summarize_split(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(len(df)),
        "unique_clusters": int(df["cluster_id"].nunique()),
        "queue_counts": {str(k): int(v) for k, v in df["queue"].value_counts().items()},
        "priority_counts": {str(k): int(v) for k, v in df["priority"].value_counts().items()},
    }


def verify_split_integrity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Assert zero cluster leakage, zero text overlap, and full class coverage."""
    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, df in splits.items():
        if len(df) == 0:
            raise AssertionError(f"Split '{name}' is empty.")

    c_train = set(train_df["cluster_id"].tolist())
    c_val = set(val_df["cluster_id"].tolist())
    c_test = set(test_df["cluster_id"].tolist())
    if (c_train & c_val) or (c_train & c_test) or (c_val & c_test):
        raise AssertionError("Cluster leakage detected across train/val/test splits!")

    t_train = set(train_df["text"].tolist())
    t_val = set(val_df["text"].tolist())
    t_test = set(test_df["text"].tolist())
    if (t_train & t_val) or (t_train & t_test) or (t_val & t_test):
        raise AssertionError("Exact text overlap detected across train/val/test splits!")

    for target in ("queue", "priority"):
        train_classes = set(train_df[target].unique())
        for name in ("val", "test"):
            split_classes = set(splits[name][target].unique())
            if split_classes != train_classes:
                raise AssertionError(
                    f"Class mismatch for '{target}' in '{name}': "
                    f"missing={train_classes - split_classes}"
                )


def save_locked_splits(
    result: SplitResult,
    *,
    processed_dir: Path,
    manifest_output_path: Path,
) -> dict[str, Path]:
    """Persist train/val/test parquet files and the JSON split manifest."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"

    result.train_df.to_parquet(train_path, index=False)
    result.val_df.to_parquet(val_path, index=False)
    result.test_df.to_parquet(test_path, index=False)

    manifest_output_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_output_path.open("w", encoding="utf-8") as f:
        json.dump(result.manifest, f, indent=2, ensure_ascii=False)

    return {
        "train": train_path,
        "val": val_path,
        "test": test_path,
        "manifest": manifest_output_path,
    }


def generate_splits_from_config(
    dataset_cfg: DatasetConfig,
    audit_cfg: AuditConfig,
    *,
    language: str = "en",
    n_splits: int = 7,
    random_state: int = 42,
    manifest_output_path: Path | None = None,
) -> tuple[SplitResult, dict[str, Path]]:
    """Load raw CSV, generate locked splits, and save outputs."""
    csv_path = dataset_cfg.raw_dir / dataset_cfg.filename
    raw_df = load_tickets_dataframe(csv_path)
    sha = compute_sha256(csv_path)
    result = create_locked_splits(
        raw_df,
        language=language,
        near_dup_threshold=audit_cfg.near_duplicate_threshold,
        max_features=audit_cfg.near_duplicate_max_features,
        n_splits=n_splits,
        random_state=random_state,
        dataset_sha256=sha,
    )
    out_manifest = manifest_output_path or (
        dataset_cfg.processed_dir.parent.parent / "reports" / "splits" / "split_manifest.json"
    )
    paths = save_locked_splits(
        result,
        processed_dir=dataset_cfg.processed_dir,
        manifest_output_path=out_manifest,
    )
    return result, paths
