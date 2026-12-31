"""Unit tests for ticket preprocessing and group-aware stratified splitting."""

from __future__ import annotations

import pandas as pd

from smartsupport.data.preprocess import clean_ticket_field, format_ticket_input
from smartsupport.data.split import assign_near_duplicate_clusters, create_locked_splits


def test_clean_ticket_field_strips_html_br_and_preserves_placeholders() -> None:
    raw = "Hello <name>,<br><br/> please reset <acc_num>  today."
    cleaned = clean_ticket_field(raw)
    assert cleaned == "Hello <name>, please reset <acc_num> today."
    formatted = format_ticket_input(None, raw)
    assert formatted.startswith("Subject: (missing)\nBody: Hello <name>")


def test_near_duplicate_clusters_link_similar_texts() -> None:
    texts = [
        "Please help reset my VPN certificate on Windows 11 laptop urgently",
        "Please help reset my VPN certificate on Windows 11 laptop quickly",
        "Invoice #4421 shows double tax billing charge this month",
    ]
    clusters = assign_near_duplicate_clusters(texts, threshold=0.75)
    assert clusters[0] == clusters[1]
    assert clusters[0] != clusters[2]


def test_create_locked_splits_prevents_cluster_leakage() -> None:
    rows = []
    queues = ["Technical Support", "Billing and Payments"]
    priorities = ["high", "medium", "low"]
    idx = 0
    for q in queues:
        for p in priorities:
            for rep in range(6):
                rows.append(
                    {
                        "subject": f"{q} ticket {rep}",
                        "body": f"Unique issue details number {idx} for {q} with priority {p}.",
                        "answer": "Secret answer that must be dropped.",
                        "queue": q,
                        "priority": p,
                        "language": "en",
                        "version": 400,
                        "type": "Incident",
                    }
                )
                idx += 1

    # Add a 3-ticket near-duplicate cluster that must stay together in one split.
    for suffix in ("urgently today", "right now today", "immediately today"):
        rows.append(
            {
                "subject": "VPN authentication certificate failure",
                "body": f"Corporate VPN certificate throws TLS error on login {suffix}",
                "answer": "Dropped answer.",
                "queue": "Technical Support",
                "priority": "high",
                "language": "en",
                "version": 400,
                "type": "Incident",
            }
        )

    df = pd.DataFrame(rows)
    result = create_locked_splits(df, language="en", near_dup_threshold=0.75, n_splits=4)

    for split_df in (result.train_df, result.val_df, result.test_df):
        assert "answer" not in split_df.columns
        assert "version" not in split_df.columns

    # Verify the near-duplicate VPN tickets all landed in the same split.
    all_df = pd.concat([result.train_df, result.val_df, result.test_df], ignore_index=True)
    vpn_splits = all_df[all_df["subject_clean"].str.contains("VPN")]["split"].unique()
    assert len(vpn_splits) == 1
