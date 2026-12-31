"""Train and compare the full SmartSupport AI model ladder in MLflow on locked splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartsupport.config import load_data_config, load_project_env  # noqa: E402
from smartsupport.mlops.mlflow_utils import log_training_run, set_model_alias  # noqa: E402
from smartsupport.mlops.retrain_gate import GatePolicy, select_best_ladder_champion  # noqa: E402
from smartsupport.modeling.baselines import train_and_evaluate_baseline  # noqa: E402
from smartsupport.monitoring.drift import build_drift_baseline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train model ladder on locked splits and register champions in MLflow."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["queue", "priority"],
        choices=["queue", "priority"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "tfidf_logreg",
            "tfidf_linear_svm",
            "minilm_logreg",
            "distilbert_pytorch",
            "distilbert_onnx",
        ],
        choices=[
            "tfidf_logreg",
            "tfidf_linear_svm",
            "minilm_logreg",
            "distilbert_pytorch",
            "distilbert_onnx",
        ],
    )
    parser.add_argument("--distilbert-epochs", type=int, default=2)
    parser.add_argument("--distilbert-max-steps", type=int, default=-1)
    parser.add_argument("--distilbert-max-length", type=int, default=192)
    parser.add_argument("--distilbert-batch-size", type=int, default=16)
    parser.add_argument("--distilbert-lr", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Overwrite existing results JSON instead of merging by (task, model_name).",
    )
    return parser.parse_args()


def _load_locked_splits(
    processed_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str | None]:
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    manifest_file = PROJECT_ROOT / "reports" / "splits" / "split_manifest.json"
    sha = None
    if manifest_file.exists():
        sha = json.loads(manifest_file.read_text(encoding="utf-8")).get("dataset_sha256")
    return train_df, val_df, test_df, sha


def _candidate_record(
    *,
    task: str,
    model_name: str,
    val_eval: Any,
    test_eval: Any,
    latency_stats: dict[str, float],
    model_size_mb: float,
    train_time_sec: float,
    artifact_dir: Path,
    mlflow_info: dict[str, Any],
) -> dict[str, Any]:
    return {
        "task": task,
        "model_name": model_name,
        "val_accuracy": val_eval.metrics["accuracy"],
        "val_macro_f1": val_eval.metrics["macro_f1"],
        "val_weighted_f1": val_eval.metrics["weighted_f1"],
        "val_min_class_recall": val_eval.metrics["min_class_recall"],
        "val_high_priority_recall": val_eval.metrics.get("high_priority_recall"),
        "test_accuracy": test_eval.metrics["accuracy"],
        "test_macro_f1": test_eval.metrics["macro_f1"],
        "test_weighted_f1": test_eval.metrics["weighted_f1"],
        "test_min_class_recall": test_eval.metrics["min_class_recall"],
        "test_high_priority_recall": test_eval.metrics.get("high_priority_recall"),
        "val_latency_p50_ms": latency_stats["latency_p50_ms"],
        "val_latency_p95_ms": latency_stats["latency_p95_ms"],
        "model_size_mb": model_size_mb,
        "train_time_sec": round(train_time_sec, 2),
        "artifact_dir": str(artifact_dir),
        "run_id": mlflow_info["run_id"],
        "model_version": mlflow_info["model_version"],
        "is_champion": False,
    }


def _render_leaderboard_markdown(rows: list[dict[str, Any]], champions: dict[str, Any]) -> str:
    header = (
        "| Task | Model | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | "
        "Top/Min Recall | p95 Latency (ms) | Size (MB) | Train (s) | Status |"
    )
    lines = [
        "# SmartSupport AI — Model Ladder & Promotion Report",
        "",
        header,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        sec = (
            r["test_high_priority_recall"]
            if r["task"] == "priority"
            else r["test_min_class_recall"]
        )
        status = "**Champion**" if r["is_champion"] else "Challenger"
        lines.append(
            f"| `{r['task']}` | `{r['model_name']}` | {r['val_macro_f1']:.4f} | "
            f"{r['val_accuracy']:.4f} | {r['test_macro_f1']:.4f} | {r['test_accuracy']:.4f} | "
            f"{sec:.4f} | {r['val_latency_p95_ms']:.2f} | {r['model_size_mb']:.2f} | "
            f"{r['train_time_sec']:.1f} | {status} |"
        )
    lines.extend(["", "## Champion Selection Decisions", ""])
    for task, info in champions.items():
        lines.append(
            f"- **`{task}` champion:** `{info['model_name']}` "
            f"(MLflow v{info['model_version']}, run `{info['run_id']}`)"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    load_project_env()
    args = parse_args()
    cfg = load_data_config()
    train_df, val_df, test_df, dataset_sha = _load_locked_splits(cfg.dataset.processed_dir)

    artifact_root = PROJECT_ROOT / "models" / "artifacts"
    embedding_cache_dir = cfg.dataset.processed_dir / "embeddings_minilm"
    reports_models_dir = PROJECT_ROOT / "reports" / "models"
    reports_models_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    champions_manifest: dict[str, Any] = {}
    champion_val_probas: dict[str, Any] = {}

    for task in args.tasks:
        task_candidates: list[dict[str, Any]] = []
        task_val_probas: dict[str, Any] = {}
        pt_checkpoint_dir: Path | None = None

        for model_name in args.models:
            print(f"\n=== Training task={task} | model={model_name} ===")
            if model_name in ("tfidf_logreg", "tfidf_linear_svm"):
                res = train_and_evaluate_baseline(
                    model_name=model_name,
                    task=task,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    artifact_root=artifact_root,
                    random_state=args.seed,
                )
                mlflow_info = log_training_run(
                    task=task,
                    model_name=model_name,
                    params=res.params,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    val_df=val_df,
                    val_pred=res.val_pred,
                    val_proba=res.val_proba,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.train_time_sec,
                    dataset_sha256=dataset_sha,
                    sklearn_estimator=res.pipeline,
                )
                task_val_probas[model_name] = res.val_proba
                rec = _candidate_record(
                    task=task,
                    model_name=model_name,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.train_time_sec,
                    artifact_dir=res.artifact_dir,
                    mlflow_info=mlflow_info,
                )
                task_candidates.append(rec)

            elif model_name == "minilm_logreg":
                from smartsupport.modeling.minilm import train_and_evaluate_minilm

                res = train_and_evaluate_minilm(
                    task=task,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    embedding_cache_dir=embedding_cache_dir,
                    artifact_root=artifact_root,
                    random_state=args.seed,
                )
                mlflow_info = log_training_run(
                    task=task,
                    model_name=model_name,
                    params=res.params,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    val_df=val_df,
                    val_pred=res.val_pred,
                    val_proba=res.val_proba,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.train_time_sec,
                    dataset_sha256=dataset_sha,
                    bundle_dir=res.artifact_dir,
                )
                task_val_probas[model_name] = res.val_proba
                rec = _candidate_record(
                    task=task,
                    model_name=model_name,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.train_time_sec,
                    artifact_dir=res.artifact_dir,
                    mlflow_info=mlflow_info,
                )
                task_candidates.append(rec)

            elif model_name == "distilbert_pytorch":
                from smartsupport.modeling.distilbert import train_and_evaluate_distilbert

                res = train_and_evaluate_distilbert(
                    task=task,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    artifact_root=artifact_root,
                    max_length=args.distilbert_max_length,
                    epochs=args.distilbert_epochs,
                    batch_size=args.distilbert_batch_size,
                    learning_rate=args.distilbert_lr,
                    max_steps=args.distilbert_max_steps,
                    random_state=args.seed,
                )
                pt_checkpoint_dir = res.checkpoint_dir
                mlflow_info = log_training_run(
                    task=task,
                    model_name=model_name,
                    params=res.params,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    val_df=val_df,
                    val_pred=res.val_pred,
                    val_proba=res.val_proba,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.train_time_sec,
                    dataset_sha256=dataset_sha,
                    bundle_dir=res.checkpoint_dir,
                )
                task_val_probas[model_name] = res.val_proba
                rec = _candidate_record(
                    task=task,
                    model_name=model_name,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.train_time_sec,
                    artifact_dir=res.checkpoint_dir.parent,
                    mlflow_info=mlflow_info,
                )
                task_candidates.append(rec)

            elif model_name == "distilbert_onnx":
                from smartsupport.modeling.onnx_export import export_and_benchmark_onnx

                ckpt = pt_checkpoint_dir or (
                    artifact_root / task / "distilbert_pytorch" / "best_model"
                )
                res = export_and_benchmark_onnx(
                    task=task,
                    pytorch_checkpoint_dir=ckpt,
                    val_df=val_df,
                    test_df=test_df,
                    artifact_root=artifact_root,
                    max_length=args.distilbert_max_length,
                )
                mlflow_info = log_training_run(
                    task=task,
                    model_name=model_name,
                    params=res.params,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    val_df=val_df,
                    val_pred=res.val_pred,
                    val_proba=res.val_proba,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.export_time_sec,
                    dataset_sha256=dataset_sha,
                    bundle_dir=res.onnx_dir,
                )
                task_val_probas[model_name] = res.val_proba
                rec = _candidate_record(
                    task=task,
                    model_name=model_name,
                    val_eval=res.val_eval,
                    test_eval=res.test_eval,
                    latency_stats=res.latency_stats,
                    model_size_mb=res.model_size_mb,
                    train_time_sec=res.export_time_sec,
                    artifact_dir=res.onnx_dir,
                    mlflow_info=mlflow_info,
                )
                task_candidates.append(rec)

        winner, _ = select_best_ladder_champion(task_candidates, task=task, policy=GatePolicy())
        winner["is_champion"] = True
        champions_manifest[task] = winner
        champion_val_probas[task] = task_val_probas[winner["model_name"]]

        if winner["model_version"]:
            set_model_alias(task=task, version=winner["model_version"], alias="champion")
            for cand in task_candidates:
                if cand["model_name"] != winner["model_name"] and cand["model_version"]:
                    set_model_alias(task=task, version=cand["model_version"], alias="challenger")
                    break

        all_rows.extend(task_candidates)

    results_file = reports_models_dir / "model_ladder_results.json"
    existing_rows: list[dict[str, Any]] = []
    if not args.fresh and results_file.exists():
        existing_rows = json.loads(results_file.read_text(encoding="utf-8"))

    merged_map: dict[tuple[str, str], dict[str, Any]] = {
        (r["task"], r["model_name"]): dict(r, is_champion=False) for r in existing_rows
    }
    for row in all_rows:
        merged_map[(row["task"], row["model_name"])] = dict(row, is_champion=False)

    final_rows: list[dict[str, Any]] = []
    for task_name in sorted({k[0] for k in merged_map}):
        t_cands = [v for (t, _), v in merged_map.items() if t == task_name]
        winner, _ = select_best_ladder_champion(t_cands, task=task_name, policy=GatePolicy())
        winner["is_champion"] = True
        champions_manifest[task_name] = winner
        if winner["model_version"]:
            set_model_alias(task=task_name, version=winner["model_version"], alias="champion")
            for cand in t_cands:
                if cand["model_name"] != winner["model_name"] and cand["model_version"]:
                    set_model_alias(
                        task=task_name,
                        version=cand["model_version"],
                        alias="challenger",
                    )
                    break
        final_rows.extend(t_cands)

    results_file.write_text(json.dumps(final_rows, indent=2), encoding="utf-8")
    (reports_models_dir / "champions.json").write_text(
        json.dumps(champions_manifest, indent=2), encoding="utf-8"
    )
    (reports_models_dir / "model_ladder_report.md").write_text(
        _render_leaderboard_markdown(final_rows, champions_manifest), encoding="utf-8"
    )

    if "queue" in champions_manifest and "priority" in champions_manifest:
        from smartsupport.modeling.predictor import load_task_predictor

        if "queue" not in champion_val_probas:
            q_c = champions_manifest["queue"]
            q_p = load_task_predictor(
                task="queue",
                model_name=q_c["model_name"],
                artifact_dir=Path(q_c["artifact_dir"]),
            )
            champion_val_probas["queue"] = q_p._predict_fn(val_df["text"].astype(str).tolist())
        if "priority" not in champion_val_probas:
            p_c = champions_manifest["priority"]
            p_p = load_task_predictor(
                task="priority",
                model_name=p_c["model_name"],
                artifact_dir=Path(p_c["artifact_dir"]),
            )
            champion_val_probas["priority"] = p_p._predict_fn(val_df["text"].astype(str).tolist())

        build_drift_baseline(
            val_df=val_df,
            queue_proba=champion_val_probas["queue"],
            priority_proba=champion_val_probas["priority"],
            out_path=PROJECT_ROOT / "reports" / "drift" / "baseline_stats.json",
        )

    print("\n=== Champion Summary ===")
    print(json.dumps(champions_manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
