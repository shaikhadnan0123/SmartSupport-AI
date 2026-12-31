# Dataset Audit Report (`language=en`)

- **Generated (UTC):** `2026-12-31T01:39:59.380510+00:00`
- **Dataset:** `Tobi-Bueck/customer-support-tickets` / `aa_dataset-tickets-multi-lang-5-2-50-version.csv`
- **License:** `CC BY-NC 4.0` — Tobi-Bueck/customer-support-tickets (Hugging Face), used strictly for non-commercial learning and portfolio evaluation.
- **SHA-256:** `f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0`
- **File Size:** 24.792 MB | **Raw Rows:** 28,587 | **Audited Slice Rows:** 16,338
- **Timestamp / SLA Columns:** `[]` -> No created/resolved timestamps or SLA breach columns exist; SLA risk must be implemented as an honest, transparent rule-based score.

## 1. Language Distribution (Full Raw File)

| Language | Rows | Share (%) |
|---|---:|---:|
| `en` | 16,338 | 57.15% |
| `de` | 12,249 | 42.85% |

## 2. Missingness & Input Availability (`language=en`)

| Column | Nulls | Null % | Blank-Only | Total Missing % |
|---|---:|---:|---:|---:|
| `subject` | 2,607 | 15.96% | 0 | 15.96% |
| `body` | 0 | 0.00% | 0 | 0.00% |
| `answer` | 3 | 0.02% | 0 | 0.02% |
| `type` | 0 | 0.00% | 0 | 0.00% |
| `queue` | 0 | 0.00% | 0 | 0.00% |
| `priority` | 0 | 0.00% | 0 | 0.00% |
| `language` | 0 | 0.00% | 0 | 0.00% |
| `version` | 0 | 0.00% | 0 | 0.00% |
| `tag_1` | 0 | 0.00% | 0 | 0.00% |
| `tag_2` | 6 | 0.04% | 0 | 0.04% |
| `tag_3` | 69 | 0.42% | 0 | 0.42% |
| `tag_4` | 1,711 | 10.47% | 0 | 10.47% |
| `tag_5` | 7,922 | 48.49% | 0 | 48.49% |
| `tag_6` | 12,968 | 79.37% | 0 | 79.37% |
| `tag_7` | 15,204 | 93.06% | 0 | 93.06% |
| `tag_8` | 16,057 | 98.28% | 0 | 98.28% |

**Input availability (`subject`, `body`):** `both_present`=13,731, `subject_only`=0, `body_only`=2,607, `neither_present`=0

## 3. Exact & Near-Duplicate Analysis

- **Full-row exact duplicates:** 0 rows (0 excess)
- **Exact normalized `(subject, body)` duplicates:** 0 groups covering 0 rows (0 excess, 0.00%)
- **Exact duplicate label conflicts:** 0 queue-conflict groups, 0 priority-conflict groups (0 rows impacted)
- **Unique normalized texts:** 16,338
- **Near-duplicate pairs (TF-IDF cosine >= 0.9):** 300 pairs (>= 0.85: 868 pairs)
- **Near-duplicate clusters (>= 0.9):** 255 clusters covering 542 unique texts / 542 rows (287 excess rows; max cluster=5 rows)
- **Near-duplicate cluster label conflicts:** 0 queue-conflict clusters, 0 priority-conflict clusters

## 4. Target Label Distributions

### `queue` (10 classes, imbalance ratio=20.07x, nulls=0)

| Label | Count | % of Rows |
|---|---:|---:|
| `Technical Support` | 4,737 | 28.99% |
| `Product Support` | 3,073 | 18.81% |
| `Customer Service` | 2,410 | 14.75% |
| `IT Support` | 1,942 | 11.89% |
| `Billing and Payments` | 1,595 | 9.76% |
| `Returns and Exchanges` | 820 | 5.02% |
| `Service Outages and Maintenance` | 664 | 4.06% |
| `Sales and Pre-Sales` | 513 | 3.14% |
| `Human Resources` | 348 | 2.13% |
| `General Inquiry` | 236 | 1.44% |

### `priority` (3 classes, imbalance ratio=1.96x, nulls=0)

| Label | Count | % of Rows |
|---|---:|---:|
| `medium` | 6,618 | 40.51% |
| `high` | 6,346 | 38.84% |
| `low` | 3,374 | 20.65% |

### `type` (4 classes, imbalance ratio=3.85x, nulls=0)

| Label | Count | % of Rows |
|---|---:|---:|
| `Incident` | 6,571 | 40.22% |
| `Request` | 4,665 | 28.55% |
| `Problem` | 3,397 | 20.79% |
| `Change` | 1,705 | 10.44% |

- **Critical priority class present?** `False`
- **`queue x priority` cross-tab:** min cell count=35, zero cells=0, cells < 10 rows=0
- **Tags (`8` columns):** 886 unique tags, avg 4.7 tags/row, 0 rows with 0 tags

## 5. Text Length & Truncation Analysis

| Field | Empty | Words Min | P50 | P90 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `subject` | 2,607 | 0 | 5.0 | 8.0 | 9.0 | 12.0 | 29 |
| `body` | 0 | 1 | 55.0 | 86.0 | 90.0 | 101.0 | 168 |
| `combined_subject_body` | 0 | 2 | 60.0 | 91.0 | 96.0 | 106.0 | 172 |
| `answer` | 3 | 0 | 59.0 | 88.0 | 92.0 | 100.0 | 135 |

**Approximate token truncation (`words * 1.35` on `subject + body`):** `gt_128_approx_tokens`=959 (5.87%), `gt_256_approx_tokens`=0 (0.00%), `gt_384_approx_tokens`=0 (0.00%), `gt_512_approx_tokens`=0 (0.00%)

## 6. Leakage, Templates & PII Pattern Prevalence

- **`answer` column:** 16,335 non-empty rows (99.98%) — **MUST exclude from inputs** (post-resolution leakage).
- **Literal `queue` name mentioned in `subject + body`:** 97 rows (0.59%)
- **Template placeholders (`<...>` / `{{...}}`):** 518 rows (3.17%), 5 unique tokens. Top: `<br>` (1,105), `<tel_num>` (180), `<acc_num>` (39), `<name>` (8), `<email>` (2)
- **Regex PII-like patterns in `subject + body`:** `email`=0 (0.00%), `phone`=1 (0.01%), `url`=0 (0.00%), `ipv4`=0 (0.00%), `long_digit_sequence`=1 (0.01%)

## 7. Key Findings & Split Recommendations

- No timestamp or SLA breach columns exist; SLA risk must remain rule-based.
- Priority labels observed: ['medium', 'high', 'low']. No 'critical' priority class exists; high-priority recall will be our top severity metric.
- Queue has 10 classes with imbalance ratio 20.07x (min count: 236, max count: 4737). Macro-F1 and per-class recall are essential.
- Combined subject+body exceeds ~256 tokens for 0.0% of rows and ~512 tokens for 0.0% of rows.
- Column `answer` must be strictly excluded from training and inference inputs.
- Audited slice 'en' has 16338 of 28587 raw rows.

### Risks & Warnings
- **Warning:** Detected 0 excess exact-duplicate text rows and 542 rows in TF-IDF near-duplicate clusters (threshold >= 0.9). Deduplicate exact texts and use group-aware stratified splitting by near-duplicate cluster to avoid leakage.

- **Recommended input columns:** `['subject', 'body']`
- **Recommended excluded columns:** `['answer', 'version', 'tag_1..tag_8 (unless verified available at intake)']`
- **Recommended split strategy:** Deduplicate exact (subject, body) conflicts first, then apply group-aware stratified split (StratifiedGroupKFold / grouped holdout) by near-duplicate cluster.
