"""MiniLM sentence embedding + Logistic Regression classifier (reuses all-MiniLM-L6-v2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from smartsupport.modeling.metrics import (
    EvaluationResult,
    evaluate_predictions,
    get_artifact_size_mb,
    measure_inference_latency,
)

DEFAULT_MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class MiniLMTrainOutput:
    """Trained MiniLM + LogisticRegression classifier and evaluation outputs."""

    model_name: str
    task: str
    classifier: LogisticRegression
    labels: list[str]
    params: dict[str, Any]
    val_eval: EvaluationResult
    test_eval: EvaluationResult
    val_pred: list[str]
    val_proba: np.ndarray
    test_pred: list[str]
    test_proba: np.ndarray
    latency_stats: dict[str, float]
    model_size_mb: float
    train_time_sec: float
    artifact_dir: Path


def get_or_compute_minilm_embeddings(
    *,
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
    cache_dir: Path,
    encoder_name: str = DEFAULT_MINILM_MODEL,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SentenceTransformer]:
    """Encode splits with all-MiniLM-L6-v2 once and cache numpy arrays locally."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformer(encoder_name, device="cpu")

    def _load_or_encode(name: str, texts: list[str]) -> np.ndarray:
        path = cache_dir / f"{name}_embeddings.npy"
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] == len(texts):
                return arr
        arr = encoder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        arr = np.asarray(arr, dtype=np.float32)
        np.save(path, arr)
        return arr

    x_train = _load_or_encode("train", train_texts)
    x_val = _load_or_encode("val", val_texts)
    x_test = _load_or_encode("test", test_texts)
    return x_train, x_val, x_test, encoder


def train_and_evaluate_minilm(
    *,
    task: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    embedding_cache_dir: Path,
    artifact_root: Path,
    encoder_name: str = DEFAULT_MINILM_MODEL,
    c_value: float = 2.0,
    random_state: int = 42,
) -> MiniLMTrainOutput:
    """Train LogisticRegression on normalized MiniLM embeddings and measure end-to-end latency."""
    t0 = time.perf_counter()
    x_train_emb, x_val_emb, x_test_emb, encoder = get_or_compute_minilm_embeddings(
        train_texts=train_df["text"].astype(str).tolist(),
        val_texts=val_df["text"].astype(str).tolist(),
        test_texts=test_df["text"].astype(str).tolist(),
        cache_dir=embedding_cache_dir,
        encoder_name=encoder_name,
    )

    y_train = train_df[task].astype(str).tolist()
    y_val = val_df[task].astype(str).tolist()
    y_test = test_df[task].astype(str).tolist()

    clf = LogisticRegression(
        C=c_value,
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )
    clf.fit(x_train_emb, y_train)
    train_time = time.perf_counter() - t0

    labels = [str(lbl) for lbl in clf.classes_]
    val_pred = [str(p) for p in clf.predict(x_val_emb)]
    val_proba = clf.predict_proba(x_val_emb)
    test_pred = [str(p) for p in clf.predict(x_test_emb)]
    test_proba = clf.predict_proba(x_test_emb)

    val_eval = evaluate_predictions(
        y_true=y_val,
        y_pred=val_pred,
        y_proba=val_proba,
        labels=labels,
        task=task,
        split="val",
        model_name="minilm_logreg",
        df_meta=val_df,
    )
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_pred=test_pred,
        y_proba=test_proba,
        labels=labels,
        task=task,
        split="test",
        model_name="minilm_logreg",
        df_meta=test_df,
    )

    out_dir = artifact_root / task / "minilm_logreg"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "classifier.joblib"
    joblib.dump({"encoder_name": encoder_name, "classifier": clf, "labels": labels}, bundle_path)

    # Measure true end-to-end single-ticket latency (encode + classify).
    def _predict_single(text: str) -> np.ndarray:
        emb = encoder.encode([text], show_progress_bar=False, normalize_embeddings=True)
        return clf.predict_proba(emb)

    latency_stats = measure_inference_latency(
        _predict_single,
        val_df["text"].astype(str).tolist(),
        warmup=5,
        max_samples=50,
    )
    # Include cached MiniLM backbone weights (~87 MB) or report classifier + backbone transparently.
    backbone_dir = Path(encoder._first_module().auto_model.config._name_or_path)
    backbone_mb = get_artifact_size_mb(backbone_dir) if backbone_dir.exists() else 86.7
    size_mb = round(get_artifact_size_mb(bundle_path) + backbone_mb, 3)

    params = {
        "encoder_name": encoder_name,
        "embedding_dim": int(x_train_emb.shape[1]),
        "normalize_embeddings": True,
        "classifier": "LogisticRegression",
        "C": c_value,
        "class_weight": "balanced",
        "seed": random_state,
    }

    return MiniLMTrainOutput(
        model_name="minilm_logreg",
        task=task,
        classifier=clf,
        labels=labels,
        params=params,
        val_eval=val_eval,
        test_eval=test_eval,
        val_pred=val_pred,
        val_proba=val_proba,
        test_pred=test_pred,
        test_proba=test_proba,
        latency_stats=latency_stats,
        model_size_mb=size_mb,
        train_time_sec=train_time,
        artifact_dir=out_dir,
    )
