# Dataset Audit Report (`language=all`)

- **Generated (UTC):** `2026-12-28T14:46:38.769271+00:00`
- **Dataset:** `Tobi-Bueck/customer-support-tickets` / `aa_dataset-tickets-multi-lang-5-2-50-version.csv`
- **License:** `CC BY-NC 4.0` — Tobi-Bueck/customer-support-tickets (Hugging Face), used strictly for non-commercial learning and portfolio evaluation.
- **SHA-256:** `f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0`
- **File Size:** 24.792 MB | **Raw Rows:** 28,587 | **Audited Slice Rows:** 28,587
- **Timestamp / SLA Columns:** `[]` -> No created/resolved timestamps or SLA breach columns exist; SLA risk must be implemented as an honest, transparent rule-based score.

## 1. Language Distribution (Full Raw File)

| Language | Rows | Share (%) |
|---|---:|---:|
| `en` | 16,338 | 57.15% |
| `de` | 12,249 | 42.85% |

## 2. Missingness & Input Availability (`language=all`)

| Column | Nulls | Null % | Blank-Only | Total Missing % |
|---|---:|---:|---:|---:|
| `subject` | 3,838 | 13.43% | 0 | 13.43% |
| `body` | 0 | 0.00% | 0 | 0.00% |
| `answer` | 7 | 0.02% | 0 | 0.02% |
| `type` | 0 | 0.00% | 0 | 0.00% |
| `queue` | 0 | 0.00% | 0 | 0.00% |
| `priority` | 0 | 0.00% | 0 | 0.00% |
| `language` | 0 | 0.00% | 0 | 0.00% |
| `version` | 0 | 0.00% | 0 | 0.00% |
| `tag_1` | 0 | 0.00% | 0 | 0.00% |
| `tag_2` | 13 | 0.05% | 0 | 0.05% |
| `tag_3` | 136 | 0.48% | 0 | 0.48% |
| `tag_4` | 3,058 | 10.70% | 0 | 10.70% |
| `tag_5` | 14,042 | 49.12% | 0 | 49.12% |
| `tag_6` | 22,713 | 79.45% | 0 | 79.45% |
| `tag_7` | 26,547 | 92.86% | 0 | 92.86% |
| `tag_8` | 28,022 | 98.02% | 0 | 98.02% |

**Input availability (`subject`, `body`):** `both_present`=24,749, `subject_only`=0, `body_only`=3,838, `neither_present`=0

## 3. Exact & Near-Duplicate Analysis

- **Full-row exact duplicates:** 0 rows (0 excess)
- **Exact normalized `(subject, body)` duplicates:** 1 groups covering 2 rows (1 excess, 0.00%)
- **Exact duplicate label conflicts:** 0 queue-conflict groups, 0 priority-conflict groups (0 rows impacted)
- **Unique normalized texts:** 28,586
- **Near-duplicate pairs (TF-IDF cosine >= 0.9):** 356 pairs (>= 0.85: 1,066 pairs)
- **Near-duplicate clusters (>= 0.9):** 295 clusters covering 634 unique texts / 634 rows (339 excess rows; max cluster=5 rows)
- **Near-duplicate cluster label conflicts:** 1 queue-conflict clusters, 0 priority-conflict clusters

## 4. Target Label Distributions

### `queue` (10 classes, imbalance ratio=20.65x, nulls=0)

| Label | Count | % of Rows |
|---|---:|---:|
| `Technical Support` | 8,362 | 29.25% |
| `Product Support` | 5,252 | 18.37% |
| `Customer Service` | 4,268 | 14.93% |
| `IT Support` | 3,433 | 12.01% |
| `Billing and Payments` | 2,788 | 9.75% |
| `Returns and Exchanges` | 1,437 | 5.03% |
| `Service Outages and Maintenance` | 1,148 | 4.02% |
| `Sales and Pre-Sales` | 918 | 3.21% |
| `Human Resources` | 576 | 2.01% |
| `General Inquiry` | 405 | 1.42% |

### `priority` (3 classes, imbalance ratio=1.95x, nulls=0)

| Label | Count | % of Rows |
|---|---:|---:|
| `medium` | 11,515 | 40.28% |
| `high` | 11,178 | 39.10% |
| `low` | 5,894 | 20.62% |

### `type` (4 classes, imbalance ratio=3.92x, nulls=0)

| Label | Count | % of Rows |
|---|---:|---:|
| `Incident` | 11,466 | 40.11% |
| `Request` | 8,187 | 28.64% |
| `Problem` | 6,012 | 21.03% |
| `Change` | 2,922 | 10.22% |

- **Critical priority class present?** `False`
- **`queue x priority` cross-tab:** min cell count=52, zero cells=0, cells < 10 rows=0
- **Tags (`8` columns):** 1,254 unique tags, avg 4.69 tags/row, 0 rows with 0 tags

## 5. Text Length & Truncation Analysis

| Field | Empty | Words Min | P50 | P90 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `subject` | 3,838 | 0 | 5.0 | 8.0 | 9.0 | 12.0 | 77 |
| `body` | 0 | 1 | 54.0 | 87.0 | 92.0 | 104.0 | 175 |
| `combined_subject_body` | 0 | 1 | 59.0 | 92.0 | 97.0 | 110.0 | 180 |
| `answer` | 7 | 0 | 58.0 | 89.0 | 94.0 | 102.0 | 135 |

**Approximate token truncation (`words * 1.35` on `subject + body`):** `gt_128_approx_tokens`=2,082 (7.28%), `gt_256_approx_tokens`=0 (0.00%), `gt_384_approx_tokens`=0 (0.00%), `gt_512_approx_tokens`=0 (0.00%)

## 6. Leakage, Templates & PII Pattern Prevalence

- **`answer` column:** 28,580 non-empty rows (99.98%) — **MUST exclude from inputs** (post-resolution leakage).
- **Literal `queue` name mentioned in `subject + body`:** 176 rows (0.62%)
- **Template placeholders (`<...>` / `{{...}}`):** 1,052 rows (3.68%), 5 unique tokens. Top: `<br>` (2,201), `<tel_num>` (396), `<acc_num>` (105), `<name>` (26), `<email>` (2)
- **Regex PII-like patterns in `subject + body`:** `email`=0 (0.00%), `phone`=1 (0.00%), `url`=0 (0.00%), `ipv4`=0 (0.00%), `long_digit_sequence`=1 (0.00%)

## 7. Key Findings & Split Recommendations

- No timestamp or SLA breach columns exist; SLA risk must remain rule-based.
- Priority labels observed: ['medium', 'high', 'low']. No 'critical' priority class exists; high-priority recall will be our top severity metric.
- Queue has 10 classes with imbalance ratio 20.65x (min count: 405, max count: 8362). Macro-F1 and per-class recall are essential.
- Combined subject+body exceeds ~256 tokens for 0.0% of rows and ~512 tokens for 0.0% of rows.
- Column `answer` must be strictly excluded from training and inference inputs.
- Audited slice 'all' has 28587 of 28587 raw rows.

### Risks & Warnings
- **Warning:** Detected 1 excess exact-duplicate text rows and 634 rows in TF-IDF near-duplicate clusters (threshold >= 0.9). Deduplicate exact texts and use group-aware stratified splitting by near-duplicate cluster to avoid leakage.

- **Recommended input columns:** `['subject', 'body']`
- **Recommended excluded columns:** `['answer', 'version', 'tag_1..tag_8 (unless verified available at intake)']`
- **Recommended split strategy:** Deduplicate exact (subject, body) conflicts first, then apply group-aware stratified split (StratifiedGroupKFold / grouped holdout) by near-duplicate cluster.
