"""DistilBERT fine-tuning pipeline using Hugging Face Trainer + PyTorch."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from torch import nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from smartsupport.modeling.metrics import (
    EvaluationResult,
    evaluate_predictions,
    get_artifact_size_mb,
    measure_inference_latency,
)

DEFAULT_DISTILBERT_MODEL = "distilbert-base-uncased"


@dataclass
class DistilBertTrainOutput:
    """Fine-tuned DistilBERT checkpoint, evaluation results, latency, and artifact directory."""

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
    train_time_sec: float
    checkpoint_dir: Path


class WeightedTrainer(Trainer):
    """Hugging Face Trainer with optional smoothed class-weighted CrossEntropyLoss."""

    def __init__(
        self,
        *args: Any,
        class_weights: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs["labels"]
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        logits = outputs.logits
        weight = (
            self._class_weights.to(logits.device)
            if self._class_weights is not None
            else None
        )
        loss_fct = nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _compute_class_weights(
    y_ids: list[int],
    num_labels: int,
    power: float,
) -> torch.Tensor | None:
    if power <= 0.0:
        return None
    counts = np.bincount(np.array(y_ids, dtype=np.int64), minlength=num_labels).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_weights = len(y_ids) / (num_labels * counts)
    scaled = np.power(raw_weights, power)
    scaled = scaled / np.mean(scaled)
    return torch.tensor(scaled, dtype=torch.float32)


def train_and_evaluate_distilbert(
    *,
    task: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    artifact_root: Path,
    base_model: str = DEFAULT_DISTILBERT_MODEL,
    max_length: int = 192,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 3e-5,
    weight_decay: float = 0.01,
    class_weight_power: float = 0.5,
    max_steps: int = -1,
    random_state: int = 42,
) -> DistilBertTrainOutput:
    """Fine-tune DistilBERT with dynamic padding, early stopping, and macro-F1 selection."""
    set_seed(random_state)
    labels = sorted(train_df[task].astype(str).unique().tolist())
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(base_model)

    def _to_hf_dataset(df: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict(
            {
                "text": df["text"].astype(str).tolist(),
                "label": [label2id[str(lbl)] for lbl in df[task].tolist()],
            }
        )
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = _to_hf_dataset(train_df)
    val_ds = _to_hf_dataset(val_df)
    test_ds = _to_hf_dataset(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    out_dir = artifact_root / task / "distilbert_pytorch"
    tmp_ckpt_dir = out_dir / "trainer_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    eval_strategy = "steps" if max_steps > 0 else "epoch"
    eval_steps = max_steps if max_steps > 0 else None
    warmup_steps = min(50, max(5, max_steps // 6)) if max_steps > 0 else 50

    training_args = TrainingArguments(
        output_dir=str(tmp_ckpt_dir),
        eval_strategy=eval_strategy,
        save_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_steps=eval_steps,
        logging_strategy="steps",
        logging_steps=20,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=epochs,
        max_steps=max_steps,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=random_state,
        fp16=use_cuda,
        report_to=[],
        dataloader_num_workers=0,
    )

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, y_true = eval_pred
        preds = np.argmax(logits, axis=1)
        macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
        acc = float(np.mean(preds == y_true))
        return {"macro_f1": macro_f1, "accuracy": acc}

    class_weights = _compute_class_weights(
        [label2id[str(lbl)] for lbl in train_df[task].tolist()],
        num_labels=len(labels),
        power=class_weight_power,
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        class_weights=class_weights,
    )

    t0 = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - t0

    # Save clean best checkpoint (without optimizer states) for fair size measurement & ONNX export.
    best_model_dir = out_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    (best_model_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    val_outputs = trainer.predict(val_ds)
    val_proba = _softmax(val_outputs.predictions)
    val_pred = [id2label[int(i)] for i in np.argmax(val_proba, axis=1)]

    test_outputs = trainer.predict(test_ds)
    test_proba = _softmax(test_outputs.predictions)
    test_pred = [id2label[int(i)] for i in np.argmax(test_proba, axis=1)]

    val_eval = evaluate_predictions(
        y_true=val_df[task].astype(str).tolist(),
        y_pred=val_pred,
        y_proba=val_proba,
        labels=labels,
        task=task,
        split="val",
        model_name="distilbert_pytorch",
        df_meta=val_df,
    )
    test_eval = evaluate_predictions(
        y_true=test_df[task].astype(str).tolist(),
        y_pred=test_pred,
        y_proba=test_proba,
        labels=labels,
        task=task,
        split="test",
        model_name="distilbert_pytorch",
        df_meta=test_df,
    )

    # CPU single-ticket inference latency benchmark on the saved best model.
    cpu_model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to("cpu")
    cpu_model.eval()

    @torch.inference_mode()
    def _predict_single(text: str) -> np.ndarray:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = cpu_model(**enc).logits.numpy()
        return _softmax(logits)

    latency_stats = measure_inference_latency(
        _predict_single,
        val_df["text"].astype(str).tolist(),
        warmup=5,
        max_samples=50,
    )
    size_mb = get_artifact_size_mb(best_model_dir)

    params = {
        "base_model": base_model,
        "max_length": max_length,
        "epochs": epochs,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "class_weight_power": class_weight_power,
        "dynamic_padding": True,
        "seed": random_state,
        "device": "cuda" if use_cuda else "cpu",
    }

    return DistilBertTrainOutput(
        model_name="distilbert_pytorch",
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
        train_time_sec=train_time,
        checkpoint_dir=best_model_dir,
    )
