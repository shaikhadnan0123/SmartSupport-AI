"""CLI script to run the SmartSupport AI dataset audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartsupport.config import load_data_config  # noqa: E402
from smartsupport.data.audit import run_dataset_audit, save_audit_reports  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the downloaded ticket dataset before locking classes or splits."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to configs/data.yaml",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Optional override path to the raw CSV file.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Language code to audit (e.g. 'en', 'de', or 'all'). Default: 'en'.",
    )
    parser.add_argument(
        "--update-docs",
        action="store_true",
        help="Also copy the Markdown audit report to docs/dataset_audit_report.md.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_data_config(args.config)
    csv_path = args.csv_path or (cfg.dataset.raw_dir / cfg.dataset.filename)

    report = run_dataset_audit(
        csv_path,
        dataset_cfg=cfg.dataset,
        audit_cfg=cfg.audit,
        language=args.language,
    )
    tag = args.language.lower()
    docs_path = (PROJECT_ROOT / "docs" / "dataset_audit_report.md") if args.update_docs else None
    json_path, md_path = save_audit_reports(
        report,
        cfg.audit.output_dir,
        tag=tag,
        docs_report_path=docs_path,
    )

    miss = report["missingness"]
    dups = report["duplicates"]
    print(f"Audit complete (language={args.language}).")
    print(f"  Raw rows: {report['provenance']['raw_row_count']:,}")
    print(f"  Audited slice rows: {miss['row_count']:,}")
    print(
        "  Exact text duplicates (excess rows): "
        f"{dups['exact_text_duplicates']['excess_duplicate_rows']:,}"
    )
    print(
        "  Near-duplicate clusters (>= "
        f"{dups['near_duplicates']['primary_threshold']}): "
        f"{dups['near_duplicates']['primary_cluster_count']:,} "
        f"({dups['near_duplicates']['primary_rows_in_clusters']:,} rows)"
    )
    print(f"  JSON report: {json_path}")
    print(f"  Markdown report: {md_path}")
    if docs_path is not None:
        print(f"  Docs copy: {docs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
