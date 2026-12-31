"""CLI script to export champion artifacts into a portable Hugging Face model bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartsupport.modeling.export_bundle import export_hf_model_bundle  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export portable queue & priority champion bundle to dist/hf-model/."
    )
    parser.add_argument(
        "--champions",
        type=Path,
        default=PROJECT_ROOT / "reports" / "models" / "champions.json",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=PROJECT_ROOT / "reports" / "splits" / "split_manifest.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "dist" / "hf-model",
    )
    parser.add_argument("--queue-threshold", type=float, default=0.45)
    parser.add_argument("--priority-threshold", type=float, default=0.52)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = export_hf_model_bundle(
        champions_manifest_path=args.champions,
        split_manifest_path=args.split_manifest,
        output_dir=args.output_dir,
        queue_confidence_threshold=args.queue_threshold,
        priority_confidence_threshold=args.priority_threshold,
        project_root=PROJECT_ROOT,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
