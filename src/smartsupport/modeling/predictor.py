"""Unified inference loader supporting TF-IDF, MiniLM, PyTorch DistilBERT, and ONNX."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from smartsupport.config import get_project_root
from smartsupport.data.preprocess import format_ticket_input


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


@dataclass
class TaskPredictor:
    """Loaded inference wrapper for one classification task (queue or priority)."""

    task: str
    model_name: str
    model_version: str
    mlflow_run_id: str
    labels: list[str]
    _predict_fn: Any

    def predict_batch(self, texts: list[str]) -> list[tuple[str, float, dict[str, float]]]:
        """Predict label, top confidence, and full class probability map for each text."""
        proba = self._predict_fn(texts)
        results: list[tuple[str, float, dict[str, float]]] = []
        for row in proba:
            best_idx = int(np.argmax(row))
            label = self.labels[best_idx]
            conf = float(row[best_idx])
            dist = {self.labels[i]: round(float(row[i]), 4) for i in range(len(self.labels))}
            results.append((label, round(conf, 4), dist))
        return results


def load_task_predictor(
    *,
    task: str,
    model_name: str,
    artifact_dir: Path,
    model_version: str = "local",
    mlflow_run_id: str = "local",
    max_length: int = 192,
) -> TaskPredictor:
    """Load any trained model family from its artifact directory into a uniform predictor."""
    if model_name in ("tfidf_logreg", "tfidf_linear_svm"):
        pipe = joblib.load(artifact_dir / "model.joblib")
        labels = [str(c) for c in pipe.classes_]
        return TaskPredictor(
            task=task,
            model_name=model_name,
            model_version=model_version,
            mlflow_run_id=mlflow_run_id,
            labels=labels,
            _predict_fn=pipe.predict_proba,
        )

    if model_name == "minilm_logreg":
        from sentence_transformers import SentenceTransformer

        bundle = joblib.load(artifact_dir / "classifier.joblib")
        encoder = SentenceTransformer(bundle["encoder_name"], device="cpu")
        clf = bundle["classifier"]
        labels = [str(c) for c in bundle["labels"]]

        def _predict_minilm(texts: list[str]) -> np.ndarray:
            emb = encoder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            return clf.predict_proba(emb)

        return TaskPredictor(
            task=task,
            model_name=model_name,
            model_version=model_version,
            mlflow_run_id=mlflow_run_id,
            labels=labels,
            _predict_fn=_predict_minilm,
        )

    if model_name == "distilbert_pytorch":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        ckpt = artifact_dir / "best_model"
        if not ckpt.exists():
            ckpt = artifact_dir
        tokenizer = AutoTokenizer.from_pretrained(ckpt)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt).to("cpu")
        model.eval()
        labels_file = ckpt / "labels.json"
        labels = (
            json.loads(labels_file.read_text(encoding="utf-8"))
            if labels_file.exists()
            else [model.config.id2label[i] for i in range(model.config.num_labels)]
        )

        @torch.inference_mode()
        def _predict_pt(texts: list[str]) -> np.ndarray:
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**enc).logits.numpy()
            return _softmax(logits)

        return TaskPredictor(
            task=task,
            model_name=model_name,
            model_version=model_version,
            mlflow_run_id=mlflow_run_id,
            labels=labels,
            _predict_fn=_predict_pt,
        )

    if model_name == "distilbert_onnx":
        import onnxruntime as ort
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(artifact_dir)
        labels = json.loads((artifact_dir / "labels.json").read_text(encoding="utf-8"))
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(artifact_dir / "model.onnx"),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        def _predict_onnx(texts: list[str]) -> np.ndarray:
            enc = tokenizer(
                texts,
                padding=True,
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

        return TaskPredictor(
            task=task,
            model_name=model_name,
            model_version=model_version,
            mlflow_run_id=mlflow_run_id,
            labels=labels,
            _predict_fn=_predict_onnx,
        )

    raise ValueError(f"Unsupported model_name '{model_name}'")


class SmartSupportPredictor:
    """Loads promoted queue and priority models from champion registry summary."""

    def __init__(
        self,
        *,
        queue_predictor: TaskPredictor,
        priority_predictor: TaskPredictor,
        confidence_threshold: float = 0.60,
        queue_confidence_threshold: float | None = None,
        priority_confidence_threshold: float | None = None,
    ) -> None:
        self.queue_predictor = queue_predictor
        self.priority_predictor = priority_predictor
        self.confidence_threshold = confidence_threshold
        self.queue_confidence_threshold = (
            queue_confidence_threshold
            if queue_confidence_threshold is not None
            else confidence_threshold
        )
        self.priority_confidence_threshold = (
            priority_confidence_threshold
            if priority_confidence_threshold is not None
            else confidence_threshold
        )

    @classmethod
    def from_champion_manifest(
        cls,
        manifest_path: Path,
        *,
        confidence_threshold: float = 0.60,
        queue_confidence_threshold: float | None = None,
        priority_confidence_threshold: float | None = None,
    ) -> SmartSupportPredictor:
        """Load promoted champion models described in reports/models/champions.json."""
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        q_info = data["queue"]
        p_info = data["priority"]

        def _resolve_artifact_dir(raw_path: str, task: str, model_name: str) -> Path:
            candidate = Path(raw_path)
            if candidate.exists():
                return candidate
            return get_project_root() / "models" / "artifacts" / task / model_name

        q_pred = load_task_predictor(
            task="queue",
            model_name=q_info["model_name"],
            artifact_dir=_resolve_artifact_dir(
                q_info["artifact_dir"], "queue", q_info["model_name"]
            ),
            model_version=str(q_info.get("model_version", "1")),
            mlflow_run_id=str(q_info.get("run_id", "local")),
        )
        p_pred = load_task_predictor(
            task="priority",
            model_name=p_info["model_name"],
            artifact_dir=_resolve_artifact_dir(
                p_info["artifact_dir"], "priority", p_info["model_name"]
            ),
            model_version=str(p_info.get("model_version", "1")),
            mlflow_run_id=str(p_info.get("run_id", "local")),
        )
        return cls(
            queue_predictor=q_pred,
            priority_predictor=p_pred,
            confidence_threshold=confidence_threshold,
            queue_confidence_threshold=queue_confidence_threshold,
            priority_confidence_threshold=priority_confidence_threshold,
        )

    def predict_formatted_texts(
        self,
        subjects: list[str | None],
        bodies: list[str],
    ) -> list[dict[str, Any]]:
        """Run both queue and priority predictions on formatted ticket inputs."""
        formatted = [format_ticket_input(s, b) for s, b in zip(subjects, bodies, strict=True)]
        q_out = self.queue_predictor.predict_batch(formatted)
        p_out = self.priority_predictor.predict_batch(formatted)

        results: list[dict[str, Any]] = []
        for idx, text in enumerate(formatted):
            q_lbl, q_conf, q_probs = q_out[idx]
            p_lbl, p_conf, p_probs = p_out[idx]
            reasons: list[str] = []
            if q_conf < self.queue_confidence_threshold:
                reasons.append(
                    f"Queue confidence {q_conf:.2f} below threshold "
                    f"{self.queue_confidence_threshold:.2f}."
                )
            if p_conf < self.priority_confidence_threshold:
                reasons.append(
                    f"Priority confidence {p_conf:.2f} below threshold "
                    f"{self.priority_confidence_threshold:.2f}."
                )
            results.append(
                {
                    "formatted_text": text,
                    "queue": q_lbl,
                    "queue_confidence": q_conf,
                    "queue_probabilities": q_probs,
                    "priority": p_lbl,
                    "priority_confidence": p_conf,
                    "priority_probabilities": p_probs,
                    "needs_human_review": len(reasons) > 0,
                    "review_reasons": reasons,
                    "queue_model_version": (
                        f"{self.queue_predictor.model_name}:v{self.queue_predictor.model_version}"
                    ),
                    "priority_model_version": (
                        f"{self.priority_predictor.model_name}:v{self.priority_predictor.model_version}"
                    ),
                }
            )
        return results
