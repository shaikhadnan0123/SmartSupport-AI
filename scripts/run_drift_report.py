"""CLI script to compute and save a drift report from logged predictions."""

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
from smartsupport.monitoring.drift import compute_drift_report  # noqa: E402
from smartsupport.storage.database import TicketLogStore  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate statistical drift report (PSI).")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=PROJECT_ROOT / "reports" / "drift" / "baseline_stats.json",
    )
    parser.add_argument("--limit", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    load_project_env()
    args = parse_args()
    if not args.baseline.exists():
        raise FileNotFoundError(f"Drift baseline missing at {args.baseline}")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    store = TicketLogStore()
    recent = store.fetch_recent_predictions(limit=args.limit)
    report = compute_drift_report(baseline=baseline, recent_logs=recent)

    out_path = PROJECT_ROOT / "reports" / "drift" / "latest_drift_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
