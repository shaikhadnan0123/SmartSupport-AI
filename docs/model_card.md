# Model Card — SmartSupport AI (`queue` & `priority` Champions)

## Model Overview

- **System:** SmartSupport AI — Enterprise Ticket Intelligence & MLOps Platform
- **Tasks:**
  1. **`queue` (10 classes):** Routes incoming support tickets to the responsible support team.
  2. **`priority` (3 classes: `low`, `medium`, `high`):** Predicts ticket urgency. *(Dataset audit verified no `critical` class exists.)*
- **Promoted Champions (MLflow Registry):**
  - `smartsupport-queue` `@champion` (`v7`, run `c1220e6f6041435f896a0d6ce012253a`): `TfidfVectorizer(ngram_range=(1,2), max_features=40000, min_df=2, sublinear_tf=True)` + `CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced"), cv=3, method="sigmoid")`
  - `smartsupport-priority` `@champion` (`v7`, run `3284c09a297b4148bbb7cd06ad44e666`): same calibrated TF-IDF + LinearSVM architecture
- **Locked Split:** `16,338` English tickets grouped by `16,059` TF-IDF near-duplicate clusters via `StratifiedGroupKFold(n_splits=7, random_state=42)` (`11,669` train / `2,335` val / `2,334` test).

## Full Model Ladder Comparison (Locked Val & Test Splits)

### Queue Classification (10 classes)

| Model | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | Test Min-Class Recall | p95 Latency (ms) | Size (MB) | Train Time | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tfidf_logreg` | 0.5775 | 0.5572 | 0.6010 | 0.5707 | **0.4806** | **4.05** | **4.72** | 20.3s | `@challenger` (`v6`) |
| `tfidf_linear_svm` | **0.6385** | **0.6270** | **0.6596** | **0.6354** | 0.4237 | 38.60 | 10.83 | 13.9s | **`@champion` (`v7`)** |
| `minilm_logreg` | 0.2953 | 0.3015 | 0.3048 | 0.3093 | 0.1503 | 185.82 | 86.72 | 6.8s (cached) | Rejected (`v8`) |
| `distilbert_pytorch` (80 CPU steps) | 0.1476 | 0.3328 | 0.1545 | 0.3466 | 0.0000 | 430.69 | 256.13 | 1982.2s | Rejected (`v4`) |
| `distilbert_onnx` (exported from `v4`) | 0.1476 | 0.3328 | 0.1545 | 0.3466 | 0.0000 | 232.07 | 256.25 | 7.1s | Rejected (`v5`) |

### Priority Classification (3 classes)

| Model | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | Test High-Priority Recall | p95 Latency (ms) | Size (MB) | Train Time | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `tfidf_logreg` | **0.6356** | 0.6441 | **0.6236** | 0.6324 | 0.6803 | **4.01** | **2.58** | 9.0s | `@challenger` (`v6`) |
| `tfidf_linear_svm` | **0.6356** | **0.6617** | 0.6181 | **0.6461** | **0.7233** | 15.47 | 4.41 | 8.9s | **`@champion` (`v7`)** |
| `minilm_logreg` | 0.4330 | 0.4385 | 0.4241 | 0.4297 | 0.4906 | 169.76 | 86.70 | 9.0s (cached) | Rejected (`v8`) |
| `distilbert_pytorch` (50 CPU steps) | 0.2242 | 0.4171 | 0.2094 | 0.4075 | 0.0287 | 478.51 | 256.11 | 1823.8s | Rejected (`v4`) |
| `distilbert_onnx` (exported from `v4`) | 0.2242 | 0.4171 | 0.2094 | 0.4075 | 0.0287 | 287.06 | 256.23 | 7.5s | Rejected (`v5`) |

## Key Engineering & Promotion Insights

1. **Why TF-IDF + Calibrated Linear SVM won:** Under local CPU hardware (`8` cores, no GPU), calibrated Linear SVM converges in seconds (`8.9s–13.9s`) across all `11,669` training tickets, uses `40,000` sparse lexical unigram/bigram features that directly capture routing & urgency cues, and meets strict production latency (`15.47–38.60 ms` p95) and artifact size (`4.4–10.8 MB`) budgets.
2. **Why frozen MiniLM underperformed:** `all-MiniLM-L6-v2` compresses general semantic paraphrase similarity into `384` dense dimensions without fine-tuning, losing fine-grained lexical distinctions (`Technical Support` vs `Product Support` vs `IT Support`) while increasing p95 latency (`147–155 ms`) and size (`86.7 MB`).
3. **Why DistilBERT was not blindly promoted (and what ONNX still proved):** Because CPU fine-tuning (`~12–18 s/step`) only allowed `80` steps (`0.11` epochs) for `queue` and `50` steps (`0.055` epochs) for `priority`, DistilBERT remained under-trained compared to full-dataset TF-IDF baselines—so the automated promotion gate rightly kept `tfidf_linear_svm` as `@champion`. Still, ONNX export verified **0.0 max absolute logit diff** against PyTorch and delivered a **1.86×–2.15× CPU speedup** (`346.12 -> 160.83 ms` p50 on `queue`; `403.77 -> 244.96 ms` p50 on `priority`).

## Responsible AI Slice & Calibration Metrics (`@champion` Validation Set)

- **Confidence separation:**
  - `queue`: mean confidence `0.4762` on correct predictions vs `0.3718` on errors (`+0.1044` margin) -> calibrated human-review default threshold `0.45`.
  - `priority`: mean confidence `0.5470` on correct predictions vs `0.4888` on errors (`+0.0582` margin) -> calibrated human-review default threshold `0.52`.
- **Slice breakdown (`subject_present` vs `subject_missing` & `type`):**
  - `queue`: `subject_present` (`1,990` rows) macro-F1 = `0.6032` | `subject_missing` (`345` rows) macro-F1 = `0.7890` | `type_Incident` = `0.6424` | `type_Request` = `0.5801`.
  - `priority`: `subject_present` (`1,990` rows) macro-F1 = `0.6003` | `subject_missing` (`345` rows) macro-F1 = `0.8378` | `type_Incident` = `0.6611` | `type_Request` = `0.5814`.
- **Safety & Governance:** Tickets below confidence thresholds trigger `needs_human_review = true`, raw PII is redacted before persistence or logging, and SLA risk uses transparent deterministic rules rather than fabricated ML predictions.
