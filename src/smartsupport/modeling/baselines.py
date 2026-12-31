"""TF-IDF linear baseline models (Logistic Regression and Calibrated Linear SVM)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from smartsupport.modeling.metrics import (
    EvaluationResult,
    evaluate_predictions,
    get_artifact_size_mb,
    measure_inference_latency,
)


@dataclass
class BaselineTrainOutput:
    """Trained baseline pipeline, evaluation results, latency, and saved artifact path."""

    model_name: str
    task: str
    pipeline: Pipeline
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


def build_tfidf_logreg_pipeline(
    *,
    max_features: int = 40000,
    c_value: float = 2.0,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Construct TF-IDF + class-balanced Logistic Regression pipeline."""
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    params = {
        "vectorizer": "tfidf",
        "ngram_range": "(1, 2)",
        "max_features": max_features,
        "min_df": 2,
        "sublinear_tf": True,
        "classifier": "LogisticRegression",
        "C": c_value,
        "class_weight": "balanced",
        "seed": random_state,
    }
    return pipe, params


def build_tfidf_svm_pipeline(
    *,
    max_features: int = 40000,
    c_value: float = 1.0,
    cv_folds: int = 3,
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any]]:
    """Construct TF-IDF + Platt-calibrated LinearSVC pipeline for reliable confidence."""
    base_svc = LinearSVC(C=c_value, class_weight="balanced", random_state=random_state)
    calibrated = CalibratedClassifierCV(estimator=base_svc, cv=cv_folds, method="sigmoid")
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", calibrated),
        ]
    )
    params = {
        "vectorizer": "tfidf",
        "ngram_range": "(1, 2)",
        "max_features": max_features,
        "min_df": 2,
        "sublinear_tf": True,
        "classifier": "CalibratedLinearSVC",
        "C": c_value,
        "calibration_method": "sigmoid",
        "calibration_cv": cv_folds,
        "class_weight": "balanced",
        "seed": random_state,
    }
    return pipe, params


def train_and_evaluate_baseline(
    *,
    model_name: str,
    task: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artifact_root: Path,
    random_state: int = 42,
) -> BaselineTrainOutput:
    """Fit a TF-IDF linear baseline and evaluate on locked val and test splits."""
    if model_name == "tfidf_logreg":
        pipe, params = build_tfidf_logreg_pipeline(random_state=random_state)
    elif model_name == "tfidf_linear_svm":
        pipe, params = build_tfidf_svm_pipeline(random_state=random_state)
    else:
        raise ValueError(f"Unknown baseline model_name: {model_name}")

    x_train = train_df["text"].astype(str).tolist()
    y_train = train_df[task].astype(str).tolist()
    x_val = val_df["text"].astype(str).tolist()
    y_val = val_df[task].astype(str).tolist()
    x_test = test_df["text"].astype(str).tolist()
    y_test = test_df[task].astype(str).tolist()

    t0 = time.perf_counter()
    pipe.fit(x_train, y_train)
    train_time = time.perf_counter() - t0

    labels = [str(lbl) for lbl in pipe.classes_]
    val_pred = [str(p) for p in pipe.predict(x_val)]
    val_proba = pipe.predict_proba(x_val)
    test_pred = [str(p) for p in pipe.predict(x_test)]
    test_proba = pipe.predict_proba(x_test)

    val_eval = evaluate_predictions(
        y_true=y_val,
        y_pred=val_pred,
        y_proba=val_proba,
        labels=labels,
        task=task,
        split="val",
        model_name=model_name,
        df_meta=val_df,
    )
    test_eval = evaluate_predictions(
        y_true=y_test,
        y_pred=test_pred,
        y_proba=test_proba,
        labels=labels,
        task=task,
        split="test",
        model_name=model_name,
        df_meta=test_df,
    )

    out_dir = artifact_root / task / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file = out_dir / "model.joblib"
    joblib.dump(pipe, model_file)

    latency_stats = measure_inference_latency(
        lambda txt: pipe.predict_proba([txt]),
        x_val,
        warmup=10,
        max_samples=100,
    )
    size_mb = get_artifact_size_mb(model_file)

    return BaselineTrainOutput(
        model_name=model_name,
        task=task,
        pipeline=pipe,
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
