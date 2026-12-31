"""CLI script to generate and verify locked group-aware stratified splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartsupport.config import load_data_config  # noqa: E402
from smartsupport.data.split import generate_splits_from_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build locked group-aware stratified train/val/test parquet splits."
    )
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--n-splits", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    cfg = load_data_config()
    args = parse_args()
    result, paths = generate_splits_from_config(
        cfg.dataset,
        cfg.audit,
        language=args.language,
        n_splits=args.n_splits,
        random_state=args.seed,
        manifest_output_path=PROJECT_ROOT / "reports" / "splits" / "split_manifest.json",
    )
    m = result.manifest
    print(f"Locked splits created (language={args.language}, seed={args.seed}).")
    print(f"  Total locked rows: {m['total_locked_rows']:,}")
    print(f"  Unique near-duplicate clusters: {m['unique_clusters']:,}")
    for split_name in ("train", "val", "test"):
        print(f"  {split_name}: {m['splits'][split_name]['rows']:,} rows -> {paths[split_name]}")
    print(f"  Manifest: {paths['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
