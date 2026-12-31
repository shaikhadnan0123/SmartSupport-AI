"""Unified inference loader supporting TF-IDF, MiniLM, PyTorch DistilBERT, and ONNX."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from smartsupport.config import get_project_root
from smartsupport.data.download import compute_sha256
from smartsupport.data.preprocess import format_ticket_input

logger = logging.getLogger("smartsupport.predictor")


def verify_file_sha256(file_path: Path, expected_sha256: str) -> None:
    """Verify a model artifact's SHA-256 digest before deserialization."""
    if not expected_sha256 or not expected_sha256.strip():
        raise ValueError(f"Missing expected SHA-256 checksum for {file_path}")
    actual = compute_sha256(file_path)
    expected = expected_sha256.strip().lower()
    if actual.lower() != expected:
        raise ValueError(
            f"SHA-256 checksum mismatch for {file_path}: expected {expected}, got {actual}"
        )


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
    artifact_dir: Path | None = None,
    model_file_path: Path | None = None,
    expected_sha256: str | None = None,
    model_version: str = "local",
    mlflow_run_id: str = "local",
    max_length: int = 192,
) -> TaskPredictor:
    """Load any trained model family from a file or artifact directory into a uniform predictor."""
    if model_name in ("tfidf_logreg", "tfidf_linear_svm"):
        if model_file_path is not None:
            resolved_file = model_file_path
        elif artifact_dir is not None:
            resolved_file = artifact_dir / "model.joblib"
        else:
            raise ValueError("Either model_file_path or artifact_dir must be provided.")
        if not resolved_file.is_file():
            raise FileNotFoundError(f"Model artifact not found at {resolved_file}")
        if expected_sha256 is not None:
            verify_file_sha256(resolved_file, expected_sha256)
        pipe = joblib.load(resolved_file)
        labels = [str(c) for c in pipe.classes_]
        return TaskPredictor(
            task=task,
            model_name=model_name,
            model_version=model_version,
            mlflow_run_id=mlflow_run_id,
            labels=labels,
            _predict_fn=pipe.predict_proba,
        )

    if artifact_dir is None:
        if model_file_path is None:
            raise ValueError("Either artifact_dir or model_file_path must be provided.")
        artifact_dir = model_file_path.parent

    if model_name == "minilm_logreg":
        from sentence_transformers import SentenceTransformer

        bundle_file = model_file_path or (artifact_dir / "classifier.joblib")
        if not bundle_file.is_file():
            raise FileNotFoundError(f"MiniLM classifier bundle not found at {bundle_file}")
        if expected_sha256 is not None:
            verify_file_sha256(bundle_file, expected_sha256)
        bundle = joblib.load(bundle_file)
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
    """Loads promoted queue and priority models from local bundles or Hugging Face Hub."""

    def __init__(
        self,
        *,
        queue_predictor: TaskPredictor,
        priority_predictor: TaskPredictor,
        confidence_threshold: float = 0.60,
        queue_confidence_threshold: float | None = None,
        priority_confidence_threshold: float | None = None,
        loaded_manifest: dict[str, Any] | None = None,
        model_source: str = "local",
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
        self.loaded_manifest = loaded_manifest
        self.model_source = model_source

    @staticmethod
    def _thresholds_from_manifest(
        data: dict[str, Any],
        *,
        confidence_threshold: float,
        queue_confidence_threshold: float | None,
        priority_confidence_threshold: float | None,
    ) -> tuple[float, float]:
        manifest_thr = data.get("confidence_thresholds", {})
        q_thr = (
            queue_confidence_threshold
            if queue_confidence_threshold is not None
            else float(manifest_thr.get("queue", confidence_threshold))
        )
        p_thr = (
            priority_confidence_threshold
            if priority_confidence_threshold is not None
            else float(manifest_thr.get("priority", confidence_threshold))
        )
        return q_thr, p_thr

    @classmethod
    def from_champion_manifest(
        cls,
        manifest_path: Path,
        *,
        confidence_threshold: float = 0.60,
        queue_confidence_threshold: float | None = None,
        priority_confidence_threshold: float | None = None,
    ) -> SmartSupportPredictor:
        """Load promoted champion models from a portable or local champions.json manifest."""
        data: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_dir = manifest_path.parent
        q_thr, p_thr = cls._thresholds_from_manifest(
            data,
            confidence_threshold=confidence_threshold,
            queue_confidence_threshold=queue_confidence_threshold,
            priority_confidence_threshold=priority_confidence_threshold,
        )

        def _load_entry(task: str) -> TaskPredictor:
            info = data[task]
            model_name = str(info["model_name"])
            expected_sha = info.get("sha256")
            artifact_rel = info.get("artifact_path")

            model_file: Path | None = None
            artifact_dir: Path | None = None

            if artifact_rel:
                rel_candidate = manifest_dir / Path(str(artifact_rel))
                if rel_candidate.is_file():
                    model_file = rel_candidate
                else:
                    raise FileNotFoundError(
                        f"Relative champion artifact '{artifact_rel}' "
                        f"not found under {manifest_dir}"
                    )
            else:
                raw_dir = info.get("artifact_dir")
                filename = "classifier.joblib" if model_name == "minilm_logreg" else "model.joblib"
                candidates = []
                if raw_dir:
                    candidates.append(Path(str(raw_dir)))
                candidates.append(get_project_root() / "models" / "artifacts" / task / model_name)
                for cand in candidates:
                    if (cand / filename).is_file() or cand.exists():
                        artifact_dir = cand
                        break
                if artifact_dir is None:
                    artifact_dir = candidates[-1]

            return load_task_predictor(
                task=task,
                model_name=model_name,
                artifact_dir=artifact_dir,
                model_file_path=model_file,
                expected_sha256=str(expected_sha) if expected_sha else None,
                model_version=str(info.get("model_version", "1")),
                mlflow_run_id=str(info.get("run_id", "local")),
            )

        return cls(
            queue_predictor=_load_entry("queue"),
            priority_predictor=_load_entry("priority"),
            confidence_threshold=confidence_threshold,
            queue_confidence_threshold=q_thr,
            priority_confidence_threshold=p_thr,
            loaded_manifest=data,
            model_source=f"local:{manifest_path.as_posix()}",
        )

    @classmethod
    def from_huggingface_hub(
        cls,
        *,
        repo_id: str,
        revision: str | None = None,
        cache_dir: Path | None = None,
        token: str | None = None,
        confidence_threshold: float = 0.60,
        queue_confidence_threshold: float | None = None,
        priority_confidence_threshold: float | None = None,
    ) -> SmartSupportPredictor:
        """Download champions.json & model files from Hugging Face Hub and verify SHA-256."""
        from huggingface_hub import hf_hub_download

        pinned_rev = revision.strip() if revision else None
        if not pinned_rev:
            logger.warning(
                "SMARTSUPPORT_MODEL_REVISION is unset for '%s'; "
                "pin an explicit commit SHA in production.",
                repo_id,
            )

        dl_kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": "model",
            "revision": pinned_rev,
        }
        if cache_dir is not None:
            dl_kwargs["cache_dir"] = str(cache_dir)
        if token:
            dl_kwargs["token"] = token

        manifest_local = Path(hf_hub_download(filename="champions.json", **dl_kwargs))
        data: dict[str, Any] = json.loads(manifest_local.read_text(encoding="utf-8"))
        q_thr, p_thr = cls._thresholds_from_manifest(
            data,
            confidence_threshold=confidence_threshold,
            queue_confidence_threshold=queue_confidence_threshold,
            priority_confidence_threshold=priority_confidence_threshold,
        )

        predictors: dict[str, TaskPredictor] = {}
        for task in ("queue", "priority"):
            info = data[task]
            rel_path = info.get("artifact_path")
            expected_sha = info.get("sha256")
            if not rel_path:
                raise ValueError(
                    f"Remote champions.json from '{repo_id}' missing 'artifact_path' for '{task}'."
                )
            if not expected_sha:
                raise ValueError(
                    f"Remote champions.json from '{repo_id}' missing 'sha256' for '{task}'."
                )
            local_model_path = Path(hf_hub_download(filename=str(rel_path), **dl_kwargs))
            predictors[task] = load_task_predictor(
                task=task,
                model_name=str(info["model_name"]),
                model_file_path=local_model_path,
                expected_sha256=str(expected_sha),
                model_version=str(info.get("model_version", "1")),
                mlflow_run_id=str(info.get("run_id", "local")),
            )

        rev_label = pinned_rev or "main"
        return cls(
            queue_predictor=predictors["queue"],
            priority_predictor=predictors["priority"],
            confidence_threshold=confidence_threshold,
            queue_confidence_threshold=q_thr,
            priority_confidence_threshold=p_thr,
            loaded_manifest=data,
            model_source=f"hf:{repo_id}@{rev_label}",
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
