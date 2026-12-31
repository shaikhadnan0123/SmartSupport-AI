"""CLI script to download the raw ticket dataset locally and verify its checksum."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartsupport.config import load_data_config  # noqa: E402
from smartsupport.data.download import download_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download SmartSupport AI ticket dataset from Hugging Face Hub into data/raw/."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to configs/data.yaml",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Override CSV filename inside the Hugging Face dataset repository.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if the file already exists locally.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_data_config(args.config)
    manifest = download_dataset(cfg.dataset, filename=args.filename, force=args.force)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
