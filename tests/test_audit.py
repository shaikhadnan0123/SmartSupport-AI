"""Unit tests for the SmartSupport AI dataset audit module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from smartsupport.config import AuditConfig, DatasetConfig
from smartsupport.data.audit import (
    audit_duplicates,
    audit_labels,
    audit_leakage_and_patterns,
    run_dataset_audit,
    save_audit_reports,
)


def _sample_configs(tmp_path: Path) -> tuple[DatasetConfig, AuditConfig]:
    ds_cfg = DatasetConfig(
        repo_id="Tobi-Bueck/customer-support-tickets",
        filename="sample.csv",
        license="CC BY-NC 4.0",
        attribution="Test attribution",
        raw_dir=tmp_path,
        processed_dir=tmp_path / "processed",
    )
    audit_cfg = AuditConfig(
        output_dir=tmp_path / "reports",
        near_duplicate_threshold=0.80,
        near_duplicate_secondary_threshold=0.70,
    )
    return ds_cfg, audit_cfg


def _sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "subject": "Billing invoice error",
                "body": (
                    "Hello <name>, my invoice #12345678 has wrong charge and tax fee. "
                    "Please check urgently and contact me at user@example.com"
                ),
                "answer": "We refunded your invoice.",
                "type": "Incident",
                "queue": "Billing and Payments",
                "priority": "high",
                "language": "en",
                "version": 50,
                "tag_1": "Billing",
                "tag_2": "Refund",
            },
            {
                "subject": "Billing invoice error ",
                "body": (
                    "Hello   <name>, my invoice #12345678 has wrong charge and tax fee. "
                    "Please check urgently and contact me at user@example.com"
                ),
                "answer": "Refund issued.",
                "type": "Incident",
                "queue": "Technical Support",  # deliberate label conflict on exact text!
                "priority": "medium",
                "language": "en",
                "version": 50,
                "tag_1": "Billing",
                "tag_2": None,
            },
            {
                "subject": "Billing invoice error",
                "body": (
                    "Hello <name>, my invoice #12345678 has wrong charge and tax fee. "
                    "Please check soon and contact me at user@example.com"
                ),
                "answer": "Checking now.",
                "type": "Incident",
                "queue": "Billing and Payments",
                "priority": "high",
                "language": "en",
                "version": 50,
                "tag_1": "Billing",
                "tag_2": None,
            },
            {
                "subject": "VPN access broken",
                "body": (
                    "Cannot connect to corporate VPN from Windows laptop, "
                    "please help Technical Support."
                ),
                "answer": "Reset your VPN profile.",
                "type": "Request",
                "queue": "Technical Support",
                "priority": "low",
                "language": "en",
                "version": 50,
                "tag_1": "Network",
                "tag_2": None,
            },
            {
                "subject": "Rechnung Fehler",
                "body": "Bitte prüfen Sie meine Rechnung.",
                "answer": "Erledigt.",
                "type": "Incident",
                "queue": "Billing and Payments",
                "priority": "low",
                "language": "de",
                "version": 50,
                "tag_1": "Billing",
                "tag_2": None,
            },
        ]
    )


def test_exact_and_near_duplicates_detect_conflicts(tmp_path: Path) -> None:
    _, audit_cfg = _sample_configs(tmp_path)
    df = _sample_dataframe()
    en_df = df[df["language"] == "en"].reset_index(drop=True)

    dups = audit_duplicates(en_df, audit_cfg)
    ex = dups["exact_text_duplicates"]
    assert ex["duplicate_groups"] == 1
    assert ex["rows_in_duplicate_groups"] == 2
    assert ex["excess_duplicate_rows"] == 1
    assert ex["queue_conflict_groups"] == 1
    assert ex["priority_conflict_groups"] == 1

    nd = dups["near_duplicates"]
    assert nd["primary_cluster_count"] >= 1
    assert nd["primary_rows_in_clusters"] >= 3


def test_labels_and_leakage_checks(tmp_path: Path) -> None:
    _, audit_cfg = _sample_configs(tmp_path)
    df = _sample_dataframe()
    en_df = df[df["language"] == "en"].reset_index(drop=True)

    labels = audit_labels(en_df)
    assert labels["priority_has_critical_class"] is False
    assert labels["queue"]["num_classes"] == 2

    leakage = audit_leakage_and_patterns(en_df, audit_cfg)
    assert leakage["suspected_leakage_columns"]["answer"]["non_empty_count"] == 4
    assert leakage["literal_queue_name_in_input_text"]["total_matching_rows"] == 1
    assert leakage["template_placeholders"]["rows_with_placeholders"] == 3
    assert leakage["pii_pattern_prevalence"]["email"]["matching_rows"] == 3
    assert leakage["pii_pattern_prevalence"]["long_digit_sequence"]["matching_rows"] == 3


def test_end_to_end_audit_and_reports(tmp_path: Path) -> None:
    ds_cfg, audit_cfg = _sample_configs(tmp_path)
    csv_path = tmp_path / "sample.csv"
    _sample_dataframe().to_csv(csv_path, index=False)

    report = run_dataset_audit(csv_path, dataset_cfg=ds_cfg, audit_cfg=audit_cfg, language="en")
    assert report["provenance"]["raw_row_count"] == 5
    assert report["provenance"]["has_timestamps"] is False
    assert report["languages"]["filtered_rows"] == 4
    assert report["missingness"]["row_count"] == 4

    json_path, md_path = save_audit_reports(report, audit_cfg.output_dir, tag="en")
    assert json_path.exists()
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "user@example.com" not in md_text  # Masked in report snippets!


def test_missing_csv_raises(tmp_path: Path) -> None:
    ds_cfg, audit_cfg = _sample_configs(tmp_path)
    with pytest.raises(FileNotFoundError):
        run_dataset_audit(tmp_path / "missing.csv", dataset_cfg=ds_cfg, audit_cfg=audit_cfg)
