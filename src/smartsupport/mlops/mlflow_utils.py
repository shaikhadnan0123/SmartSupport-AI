"""MLflow tracking, Model Registry, signature logging, and champion/challenger management."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from smartsupport.config import get_project_root
from smartsupport.modeling.metrics import (
    EvaluationResult,
    save_confusion_matrix_plot,
    save_error_examples,
)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

_SKOPS_TRUSTED_TYPES = [
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
]


def get_default_tracking_uri(root: Path | None = None) -> str:
    """Resolve MLflow tracking URI from env or default to a local SQLite registry."""
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    base = root or get_project_root()
    db_path = (base / "mlflow.db").resolve()
    return f"sqlite:///{db_path.as_posix()}"


def configure_mlflow(tracking_uri: str | None = None) -> str:
    """Configure MLflow tracking URI and return the active URI."""
    uri = tracking_uri or get_default_tracking_uri()
    mlflow.set_tracking_uri(uri)
    return uri


def get_git_commit_sha(root: Path | None = None) -> str:
    """Return the current git commit SHA or 'uncommitted' when no commits exist."""
    cwd = root or get_project_root()
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or "uncommitted"
    except Exception:
        return "uncommitted"


def registered_model_name(task: str) -> str:
    """Standard MLflow registered model name for a prediction task."""
    return f"smartsupport-{task}"


class SklearnBundlePyfunc(mlflow.pyfunc.PythonModel):
    """Unified MLflow PyFunc wrapper for custom saved joblib/ONNX/HF artifacts."""

    def __init__(self, predict_fn_name: str = "predict_proba_df") -> None:
        self.predict_fn_name = predict_fn_name

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        import joblib

        model_dir = Path(context.artifacts["bundle_dir"])
        self._bundle = joblib.load(model_dir / "bundle.joblib")

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        texts = model_input["text"].astype(str).tolist()
        preds, proba = self._bundle.predict_with_proba(texts)
        return pd.DataFrame(
            {
                "prediction": preds,
                "confidence": proba.max(axis=1).tolist(),
            }
        )


def log_training_run(
    *,
    task: str,
    model_name: str,
    params: dict[str, Any],
    val_eval: EvaluationResult,
    test_eval: EvaluationResult | None,
    val_df: pd.DataFrame,
    val_pred: list[str],
    val_proba: Any,
    latency_stats: dict[str, float],
    model_size_mb: float,
    train_time_sec: float,
    dataset_sha256: str | None,
    bundle_dir: Path | None = None,
    sklearn_estimator: Any | None = None,
    register_model: bool = True,
) -> dict[str, Any]:
    """Log parameters, metrics, artifacts, and optional Model Registry entry to MLflow."""
    configure_mlflow()
    exp_name = f"smartsupport-{task}"
    mlflow.set_experiment(exp_name)

    git_sha = get_git_commit_sha()
    reg_name = registered_model_name(task)

    with mlflow.start_run(run_name=f"{task}_{model_name}") as run:
        run_id = run.info.run_id
        mlflow.set_tags(
            {
                "task": task,
                "model_family": model_name,
                "git_commit": git_sha,
                "dataset_sha256": dataset_sha256 or "unknown",
            }
        )

        clean_params = {k: str(v) for k, v in params.items()}
        clean_params["model_name"] = model_name
        clean_params["task"] = task
        mlflow.log_params(clean_params)

        metrics_to_log: dict[str, float] = {
            f"val_{k}": float(v) for k, v in val_eval.metrics.items()
        }
        metrics_to_log.update({f"val_{k}": float(v) for k, v in latency_stats.items()})
        metrics_to_log["model_size_mb"] = float(model_size_mb)
        metrics_to_log["train_time_sec"] = round(float(train_time_sec), 3)
        if test_eval is not None:
            metrics_to_log.update({f"test_{k}": float(v) for k, v in test_eval.metrics.items()})
        mlflow.log_metrics(metrics_to_log)

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            cm_path = save_confusion_matrix_plot(
                val_eval.confusion_matrix,
                val_eval.labels,
                tmp_dir / f"{task}_{model_name}_val_cm.png",
                title=f"{task.upper()} — {model_name} (Validation)",
            )
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

            report_txt_path = tmp_dir / "classification_report_val.txt"
            report_txt_path.write_text(val_eval.classification_report_text, encoding="utf-8")
            mlflow.log_artifact(str(report_txt_path), artifact_path="evaluation")

            per_class_path = tmp_dir / "per_class_metrics_val.json"
            per_class_path.write_text(
                json.dumps(val_eval.per_class, indent=2), encoding="utf-8"
            )
            mlflow.log_artifact(str(per_class_path), artifact_path="evaluation")

            slice_path = tmp_dir / "slice_metrics_val.json"
            slice_path.write_text(
                json.dumps(val_eval.slice_metrics, indent=2), encoding="utf-8"
            )
            mlflow.log_artifact(str(slice_path), artifact_path="evaluation")

            err_path = save_error_examples(
                df=val_df,
                y_true=val_df[task].tolist(),
                y_pred=val_pred,
                y_proba=val_proba,
                labels=val_eval.labels,
                out_path=tmp_dir / "error_examples_val.json",
            )
            mlflow.log_artifact(str(err_path), artifact_path="evaluation")

            if test_eval is not None:
                test_summary = {
                    "metrics": test_eval.metrics,
                    "per_class": test_eval.per_class,
                    "slice_metrics": test_eval.slice_metrics,
                }
                test_path = tmp_dir / "test_evaluation.json"
                test_path.write_text(json.dumps(test_summary, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(test_path), artifact_path="evaluation")

        model_version: str | None = None
        if register_model:
            sample_input = pd.DataFrame({"text": val_df["text"].head(3).tolist()})
            if sklearn_estimator is not None:
                sample_texts = sample_input["text"].tolist()
                sample_out = pd.Series(sklearn_estimator.predict(sample_texts))
                sig = infer_signature(sample_texts, sample_out)
                info = mlflow.sklearn.log_model(
                    sk_model=sklearn_estimator,
                    name="model",
                    signature=sig,
                    pip_requirements=["scikit-learn", "numpy", "pandas"],
                    skops_trusted_types=_SKOPS_TRUSTED_TYPES,
                    registered_model_name=reg_name,
                )
                model_version = getattr(info, "registered_model_version", None)
            elif bundle_dir is not None and bundle_dir.exists():
                mlflow.log_artifacts(str(bundle_dir), artifact_path="model_bundle")
                top_confs = [
                    float(val_proba[i].max()) for i in range(min(3, len(val_pred)))
                ]
                sig = infer_signature(
                    sample_input,
                    pd.DataFrame(
                        {
                            "prediction": val_pred[:3],
                            "confidence": top_confs,
                        }
                    ),
                )
                client = MlflowClient()
                try:
                    client.get_registered_model(reg_name)
                except Exception:
                    client.create_registered_model(reg_name)
                mv = client.create_model_version(
                    name=reg_name,
                    source=f"runs:/{run_id}/model_bundle",
                    run_id=run_id,
                    description=f"{model_name} trained for task={task} (sig={sig is not None})",
                )
                model_version = str(mv.version)

    return {
        "run_id": run_id,
        "experiment_name": exp_name,
        "registered_model_name": reg_name,
        "model_version": str(model_version) if model_version is not None else None,
        "git_commit": git_sha,
    }


def set_model_alias(
    *,
    task: str,
    version: str,
    alias: str,
) -> None:
    """Assign an MLflow Model Registry alias (e.g., 'champion', 'challenger', 'previous')."""
    configure_mlflow()
    client = MlflowClient()
    reg_name = registered_model_name(task)
    client.set_registered_model_alias(name=reg_name, alias=alias, version=str(version))


def get_alias_version(task: str, alias: str) -> str | None:
    """Return the registered model version string for an alias, or None if unset."""
    configure_mlflow()
    client = MlflowClient()
    reg_name = registered_model_name(task)
    try:
        mv = client.get_model_version_by_alias(name=reg_name, alias=alias)
        return str(mv.version)
    except Exception:
        return None


def rollback_champion(task: str) -> dict[str, str | None]:
    """Roll back @champion alias to @previous alias in MLflow Model Registry."""
    prev_ver = get_alias_version(task, "previous")
    curr_ver = get_alias_version(task, "champion")
    if prev_ver is None:
        reg_name = registered_model_name(task)
        raise ValueError(f"No '@previous' alias found for registered model '{reg_name}'.")
    if curr_ver is not None:
        set_model_alias(task=task, version=curr_ver, alias="rolled_back")
    set_model_alias(task=task, version=prev_ver, alias="champion")
    return {"task": task, "rolled_back_from": curr_ver, "restored_champion": prev_ver}
