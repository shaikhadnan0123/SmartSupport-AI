"""Export fine-tuned DistilBERT PyTorch checkpoint to ONNX and benchmark CPU inference."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from smartsupport.modeling.metrics import (
    EvaluationResult,
    evaluate_predictions,
    get_artifact_size_mb,
    measure_inference_latency,
)


@dataclass
class OnnxExportOutput:
    """Exported ONNX model evaluation, size/latency comparison, and artifact path."""

    model_name: str
    task: str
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
    export_time_sec: float
    max_abs_logit_diff: float
    onnx_dir: Path


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _predict_onnx_batches(
    session: ort.InferenceSession,
    tokenizer: Any,
    texts: list[str],
    *,
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    all_logits: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        ort_inputs = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        logits = session.run(["logits"], ort_inputs)[0]
        all_logits.append(logits)
    return np.vstack(all_logits)


def export_and_benchmark_onnx(
    *,
    task: str,
    pytorch_checkpoint_dir: Path,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artifact_root: Path,
    max_length: int = 192,
) -> OnnxExportOutput:
    """Export PyTorch DistilBERT to ONNX, verify logit equivalence, and benchmark CPU latency."""
    if not pytorch_checkpoint_dir.exists():
        raise FileNotFoundError(f"PyTorch checkpoint not found at {pytorch_checkpoint_dir}")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(pytorch_checkpoint_dir)
    pt_model = AutoModelForSequenceClassification.from_pretrained(pytorch_checkpoint_dir).to("cpu")
    pt_model.eval()

    labels_path = pytorch_checkpoint_dir / "labels.json"
    if labels_path.exists():
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
    else:
        labels = [pt_model.config.id2label[i] for i in range(pt_model.config.num_labels)]

    onnx_dir = artifact_root / task / "distilbert_onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "model.onnx"

    # Copy tokenizer and label metadata alongside model.onnx for standalone serving.
    tokenizer.save_pretrained(str(onnx_dir))
    (onnx_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    cfg_src = pytorch_checkpoint_dir / "config.json"
    if cfg_src.exists():
        shutil.copy2(cfg_src, onnx_dir / "config.json")

    dummy = tokenizer(
        ["Sample support ticket for ONNX export verification"],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    torch.onnx.export(
        pt_model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )
    export_time = time.perf_counter() - t0

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    # Verify numerical equivalence against PyTorch on validation samples.
    probe_texts = val_df["text"].astype(str).head(8).tolist()
    probe_pt_enc = tokenizer(
        probe_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.inference_mode():
        pt_logits = pt_model(
            input_ids=probe_pt_enc["input_ids"],
            attention_mask=probe_pt_enc["attention_mask"],
        ).logits.numpy()
    ort_logits = session.run(
        ["logits"],
        {
            "input_ids": probe_pt_enc["input_ids"].numpy().astype(np.int64),
            "attention_mask": probe_pt_enc["attention_mask"].numpy().astype(np.int64),
        },
    )[0]
    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))

    val_texts = val_df["text"].astype(str).tolist()
    test_texts = test_df["text"].astype(str).tolist()

    val_logits = _predict_onnx_batches(session, tokenizer, val_texts, max_length=max_length)
    val_proba = _softmax(val_logits)
    val_pred = [labels[int(i)] for i in np.argmax(val_proba, axis=1)]

    test_logits = _predict_onnx_batches(session, tokenizer, test_texts, max_length=max_length)
    test_proba = _softmax(test_logits)
    test_pred = [labels[int(i)] for i in np.argmax(test_proba, axis=1)]

    val_eval = evaluate_predictions(
        y_true=val_df[task].astype(str).tolist(),
        y_pred=val_pred,
        y_proba=val_proba,
        labels=labels,
        task=task,
        split="val",
        model_name="distilbert_onnx",
        df_meta=val_df,
    )
    test_eval = evaluate_predictions(
        y_true=test_df[task].astype(str).tolist(),
        y_pred=test_pred,
        y_proba=test_proba,
        labels=labels,
        task=task,
        split="test",
        model_name="distilbert_onnx",
        df_meta=test_df,
    )

    def _predict_single(text: str) -> np.ndarray:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        logits = session.run(
            ["logits"],
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0]
        return _softmax(logits)

    latency_stats = measure_inference_latency(
        _predict_single,
        val_texts,
        warmup=5,
        max_samples=50,
    )
    size_mb = get_artifact_size_mb(onnx_dir)

    params = {
        "source_checkpoint": str(pytorch_checkpoint_dir),
        "opset_version": 17,
        "provider": "CPUExecutionProvider",
        "max_length": max_length,
        "max_abs_logit_diff": round(max_abs_diff, 6),
    }

    return OnnxExportOutput(
        model_name="distilbert_onnx",
        task=task,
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
        export_time_sec=export_time,
        max_abs_logit_diff=max_abs_diff,
        onnx_dir=onnx_dir,
    )
