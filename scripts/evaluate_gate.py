"""CLI script to evaluate a challenger against champion gates or perform MLflow rollback."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartsupport.config import load_project_env  # noqa: E402
from smartsupport.mlops.mlflow_utils import rollback_champion  # noqa: E402
from smartsupport.mlops.retrain_gate import GatePolicy, evaluate_promotion_gate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CI promotion gate or roll back champion."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=PROJECT_ROOT / "reports" / "models" / "model_ladder_results.json",
    )
    parser.add_argument(
        "--champions",
        type=Path,
        default=PROJECT_ROOT / "reports" / "models" / "champions.json",
    )
    parser.add_argument("--task", choices=["queue", "priority"], default="queue")
    parser.add_argument("--challenger", type=str, default=None)
    parser.add_argument("--rollback", action="store_true")
    return parser.parse_args()


def main() -> int:
    load_project_env()
    args = parse_args()
    if args.rollback:
        res = rollback_champion(args.task)
        print(json.dumps(res, indent=2))
        return 0

    rows = json.loads(args.results.read_text(encoding="utf-8"))
    champions = json.loads(args.champions.read_text(encoding="utf-8"))
    champ = champions.get(args.task)
    task_rows = [r for r in rows if r["task"] == args.task]
    if not task_rows:
        raise SystemExit(f"No model results found for task={args.task}")

    target_row = (
        next((r for r in task_rows if r["model_name"] == args.challenger), None)
        if args.challenger
        else champ or task_rows[0]
    )
    if target_row is None:
        raise SystemExit(f"Challenger '{args.challenger}' not found for task={args.task}")

    decision = evaluate_promotion_gate(
        task=args.task,
        challenger=target_row,
        champion=champ if target_row["model_name"] != (champ or {}).get("model_name") else None,
        policy=GatePolicy(),
    )
    print(
        json.dumps(
            {
                "approved": decision.approved,
                "task": decision.task,
                "challenger": decision.challenger_name,
                "champion": decision.champion_name,
                "reasons": decision.reasons,
            },
            indent=2,
        )
    )
    return 0 if decision.approved else 1


if __name__ == "__main__":
    raise SystemExit(main())
