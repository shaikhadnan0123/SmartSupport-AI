# SmartSupport AI — Technical Interview Preparation & Concept Guide

This guide connects every technology in **SmartSupport AI** to concrete code paths, verified local measurements, and concise answers for AI/ML Engineer technical rounds.

---

## 1. End-to-End Architecture & Lifecycle Summary

SmartSupport AI covers the complete ML lifecycle:
1. **Data Provenance & Audit** ([src/smartsupport/data/download.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/data/download.py), [src/smartsupport/data/audit.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/data/audit.py))
2. **Leakage-Safe Preprocessing & Group-Aware Splitting** ([src/smartsupport/data/preprocess.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/data/preprocess.py), [src/smartsupport/data/split.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/data/split.py))
3. **5-Model Comparison Ladder & Promotion Gate in MLflow** ([scripts/train_ladder.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/scripts/train_ladder.py), [src/smartsupport/mlops/retrain_gate.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/mlops/retrain_gate.py))
4. **FastAPI Production Service, PII Redaction, Rule-Based SLA & Feedback DB** ([src/smartsupport/api/app.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/api/app.py), [src/smartsupport/services/language_ai.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/services/language_ai.py), [src/smartsupport/storage/database.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/storage/database.py))
5. **Monitoring & Drift Detection (PSI)** ([src/smartsupport/monitoring/drift.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/src/smartsupport/monitoring/drift.py))
6. **CI/CD, Containers & Free-First Azure / Databricks** ([.github/workflows/ci.yml](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/.github/workflows/ci.yml), [infra/azure/main.bicep](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/infra/azure/main.bicep), [notebooks/databricks_free_edition_delta_mlflow.py](file:///c:/Users/adnan/OneDrive/Desktop/SmartSupport%20AI/notebooks/databricks_free_edition_delta_mlflow.py))

---

## 2. Core Technical Concepts You Should Explain Clearly

### A. Data Audit & Leakage Prevention
- **Repository file discovery:** `Tobi-Bueck/customer-support-tickets` contains three CSVs (`aa_dataset-tickets-multi-lang-5-2-50-version.csv` + `dataset-tickets-german_normalized_50_5_2.csv` + `dataset-tickets-multi-lang-4-20k.csv`). Loading blindly with `datasets.load_dataset(...)` merges ~61.8k rows across overlapping versions, so we pinned and SHA-256 hashed `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (`28,587` rows total; `16,338` English).
- **Target & feature honesty:**
  - `answer` (`99.98%` populated) is a **post-resolution agent response**—excluding it prevents severe target leakage.
  - `tag_1..tag_8` (`886` unique tags) and `version` are post-triage/release metadata and excluded from intake features.
  - Zero timestamp or SLA breach columns exist -> **SLA risk cannot be modeled honestly with ML**, so it is implemented via deterministic rules (`compute_sla_risk`).
  - No `critical` priority class exists (`medium`, `high`, `low` only), so `high`-priority recall is our top severity metric.
- **Near-duplicate leakage prevention:** Even with `0` exact text duplicates in English, TF-IDF 1–2 gram cosine similarity (`>= 0.90`) revealed **255 near-duplicate clusters covering 542 rows**. We computed connected components (`scipy.sparse.csgraph.connected_components`) and used `StratifiedGroupKFold(n_splits=7)` on joint `queue__priority` strata grouped by `cluster_id` (`11,669` train / `2,335` val / `2,334` test).

### B. Model Ladder, Calibration & Promotion Gate
- **Why Calibrated Linear SVM?** Raw `LinearSVC` outputs uncalibrated margins, not probabilities. Wrapping it in `CalibratedClassifierCV(..., cv=3, method="sigmoid")` applies Platt scaling so `.predict_proba()` reflects calibrated uncertainty for human-review thresholding.
- **Why did `tfidf_linear_svm` beat `minilm_logreg` and CPU-budgeted `distilbert`?**
  - `tfidf_linear_svm` achieved **`0.6596` test macro-F1** on `queue` (`38.60 ms` p95, `10.83 MB`, `13.9s` train) and **`0.6181` test macro-F1 / `0.7233` high-priority recall** on `priority` (`15.47 ms` p95, `4.41 MB`, `8.9s` train).
  - Frozen `all-MiniLM-L6-v2` embeddings scored `0.3048` (`queue`) and `0.4241` (`priority`) because general semantic similarity embeddings lose fine-grained routing keywords and urgency signals when frozen.
  - On CPU-only hardware (`8` cores, no GPU), `distilbert-base-uncased` took `~12–18 s/step` (`80` steps = `0.11` epochs for `queue`; `50` steps = `0.055` epochs for `priority`), yielding `0.1545` and `0.2094` test macro-F1. Because our promotion gate checks `macro_f1`, `high_priority_recall` / `min_class_recall`, `p95_latency`, and `model_size_mb`, the gate rightly rejected the under-trained neural model and kept `tfidf_linear_svm` as `@champion`.
- **What did ONNX export still prove?** Exporting PyTorch DistilBERT (`opset 17`) with `onnxruntime` CPUExecutionProvider produced **exact numerical equivalence (`max_abs_logit_diff = 0.0`)** and cut single-ticket CPU latency roughly in half (`346.12 -> 160.83 ms` p50 on `queue`; `403.77 -> 244.96 ms` p50 on `priority`).

### C. MLflow Tracking, Model Registry & Rollback
- **Backend:** Local SQLite tracking URI (`sqlite:///mlflow.db`) + artifacts (`mlartifacts/`)—identical client API to switching `MLFLOW_TRACKING_URI=azureml://...` for Azure ML.
- **Per-run provenance:** Logs hyperparameters, dataset SHA-256, short Git commit SHA, `val_*` & `test_*` metrics, latency percentiles, artifact size, confusion matrix PNG, per-class JSON, slice metrics JSON (`subject_present` vs `subject_missing`, `type_*`), and masked error examples.
- **Aliases (`@champion`, `@challenger`, `@previous`):** Decouples deployment from hardcoded version numbers and enables instant rollback (`scripts/evaluate_gate.py --rollback`).

### D. Security, PII Redaction, Drift & Honest Azure Cost Controls
- **PII redaction before logging:** `TicketEnrichmentService` runs Azure AI Language (`F0`, 5,000 free records/month) when enabled or deterministic local regex/placeholder masking **before** saving anything to SQLite/PostgreSQL or structured JSON logs.
- **Drift monitoring (`PSI`):** `compute_drift_report` computes Population Stability Index across input word length, `queue` / `priority` confidence distributions, and predicted label mix (`PSI < 0.10` stable, `0.10–0.25` moderate shift, `>= 0.25` significant drift).
- **Azure free-first & Private Endpoint trade-off:**
  - Uses `Azure Container Apps` Consumption (`minReplicas: 0`) + `Azure AI Language F0` + `Azure ML` tracking without always-on compute or managed online endpoints.
  - **Private Endpoints skipped on `Azure for Students` / `F0`:** Private Endpoints charge continuously (~$0.01/hr) and `F0` Cognitive Services do not support Private Link. Instead, public HTTPS endpoints are secured with `X-API-Key`, rate limiting, and Entra ID RBAC.
  - **Azure OpenAI draft adapter:** `ENABLE_AZURE_OPENAI=false` by default; no unverified LLM claims.
  - **Databricks Free Edition mirror:** PySpark Bronze/Silver/Gold Delta + Unity Catalog + MLflow notebook clearly labeled as Databricks Free Edition, not production Azure Databricks.

---

## 3. High-Yield Interview Q&A (Model Answers)

1. **Q: Why didn't you jump straight to DistilBERT and deploy it?**
   > *"On our locked 16,338-ticket English split, I compared five models in MLflow on macro-F1, high-priority recall, p95 CPU latency, and artifact size. Calibrated TF-IDF + Linear SVM trained in ~14 seconds, hit 0.6596 test macro-F1 on queue routing and 72.33% high-priority recall at 15–39 ms p95 latency and under 11 MB. On CPU-only hardware, DistilBERT only completed 0.11 epochs in 33 minutes—so our automated promotion gate kept Linear SVM as champion while ONNX export proved a ~2x CPU speedup if we fine-tune on GPU later."*

2. **Q: How did you prevent data leakage in SmartSupport AI?**
   > *"Three ways: first, our dataset audit flagged `answer` (99.98% populated agent reply) and post-triage tags/version as leakage and excluded them from inputs. Second, we pinned one release CSV instead of merging overlapping Hub files. Third, TF-IDF cosine similarity found 255 near-duplicate clusters in English tickets, so we used `StratifiedGroupKFold` grouped by cluster ID so paraphrases never split across train and test."*

3. **Q: Why is SLA risk rule-based instead of an ML model?**
   > *"Our schema audit confirmed zero created/resolved timestamps and zero SLA breach labels. Training an ML classifier on synthetic priority alone would be circular and dishonest. Instead, `compute_sla_risk` calculates a transparent score from predicted priority, operationally sensitive queues, ticket age, and sentiment, and exposes its exact reasons in the API response."*

4. **Q: Why did frozen MiniLM embeddings lose to TF-IDF here?**
   > *"Frozen `all-MiniLM-L6-v2` compresses general sentence semantics into 384 dimensions trained for semantic retrieval, which blurs narrow organizational boundaries like `Technical Support` vs `IT Support` vs `Product Support`. High-dimensional TF-IDF bigrams (40,000 features) preserve exact product, error, and urgency tokens unless the transformer weights themselves are fine-tuned."*

5. **Q: How does human-in-the-loop review and retraining work?**
   > *"Because Platt-scaled linear SVM probabilities peak around 0.45–0.59, we calibrated per-task thresholds from validation confidence separation (0.45 for 10-class queue, 0.52 for 3-class priority). Low-confidence predictions flag `needs_human_review=true`. Agents submit corrections via `POST /feedback`, stored alongside PII-redacted text in SQLAlchemy and exportable via `/feedback/export` for future retraining gated by `evaluate_gate.py`."*

6. **Q: How do you control cloud cost and handle Private Endpoints on Azure?**
   > *"All development and training ran locally first. On Azure for Students, Container Apps runs on Consumption scale-to-zero (`minReplicas: 0`), Azure AI Language uses the free `F0` tier (5,000 records/month), and `cleanup_cost_traps.ps1` prevents idle Azure ML compute or managed online endpoints. I intentionally avoided Private Endpoints on the free plan because they bill hourly and `F0` Language resources don't support Private Link; in enterprise production we'd move to Standard SKUs inside a VNet with Private Endpoints."*
