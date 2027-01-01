# SmartSupport AI — Enterprise Ticket Intelligence & MLOps Platform

An end-to-end enterprise support-ticket triage and MLOps platform built with **scikit-learn, PyTorch, Hugging Face Hub & Transformers, ONNX Runtime, MLflow, FastAPI, SQLAlchemy, Streamlit, Docker, GitHub Actions, Azure (ML / AI Language / Container Apps), and Databricks Free Edition**.

Every claim, split count, model benchmark, and chart in this repository is backed by reproducible runs on [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`, **CC BY-NC 4.0**).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data Provenance, Audit & Splitting"]
        HF["Hugging Face Dataset\nTobi-Bueck/customer-support-tickets\n(CC BY-NC 4.0)"] --> DL["scripts/download_data.py\nSHA-256 + Manifest"]
        DL --> AUD["scripts/run_audit.py\nLeakage, Duplicates, Balance"]
        AUD --> SPL["scripts/prepare_splits.py\nStratifiedGroupKFold (Cluster ID)"]
    end

    subgraph Train["2. 5-Model Ladder & MLflow Promotion Gate"]
        SPL --> M1["TF-IDF + LogReg"]
        SPL --> M2["TF-IDF + Calibrated LinearSVM"]
        SPL --> M3["MiniLM + LogReg"]
        SPL --> M4["DistilBERT (PyTorch)"]
        M4 --> M5["DistilBERT (ONNX CPU)"]
        M1 & M2 & M3 & M4 & M5 --> MLF["MLflow Tracking & Registry\n@champion & @challenger aliases"]
        MLF --> GATE["Promotion Gate\nMacro-F1, Recall, p95 Latency, Size"]
        GATE --> BUNDLE["Portable HF Bundle (SHA-256)\nAdnan014/smartsupport-ai-ticket-classifier"]
    end

    subgraph Serve["3. Serving, Security & Monitoring"]
        BUNDLE --> API["Enterprise FastAPI Service\n(/ready, /predict, /predict/csv, /feedback)"]
        BUNDLE --> ST["Streamlit Community Cloud Demo\n(streamlit_app.py, Session State)"]
        API & ST --> PII["PII Redaction & Enrichment\n(Azure AI Language F0 / Local Fallback)"]
        PII --> SLA["Rule-Based SLA Scorer\n(Transparent, Zero Fake ML)"]
        API --> DB[("SQLite / PostgreSQL\nRedacted Logs & Corrections")]
        DB --> DRIFT["PSI Drift Report\nscripts/run_drift_report.py"]
    end
```

See [docs/architecture.md](docs/architecture.md) for the step-by-step request lifecycle.

---

## Interactive Dashboards (FastAPI & Streamlit)

SmartSupport AI separates its **enterprise REST service** from its **free public portfolio UI**:

| Surface | Role | Storage & Security |
|---|---|---|
| **FastAPI Operations Dashboard** ([src/smartsupport/api/app.py](src/smartsupport/api/app.py)) | Production API (`/predict`, `/predict/batch`, `/predict/csv`, `/feedback`, `/ready`, `/metrics/summary`, `/model-info`) | Persistent SQLite/PostgreSQL logs (redacted), `SMARTSUPPORT_ADMIN_KEY` on operational/export endpoints, rate limiting, explicit CORS, structured JSON errors |
| **Streamlit Public Demo** ([streamlit_app.py](streamlit_app.py)) | Interactive portfolio demo powered by slim Python 3.12 runtime (`requirements.txt`) loading SHA-256-verified champions from Hugging Face Hub | Session-scoped ephemeral `st.session_state` (non-durable), public PII banner, CSV export of redacted predictions and agent feedback |

### Enterprise FastAPI Operations Dashboard
![SmartSupport AI FastAPI Operations Dashboard](docs/images/fastapi_dashboard.png)

### Public Streamlit Community Cloud Demo
<p align="center">
  <img src="docs/images/streamlit_demo_live.png" alt="Streamlit Community Cloud Live App" width="48%" />
  <img src="docs/images/streamlit_live_triage.png" alt="Streamlit Live Ticket Triage Form" width="48%" />
</p>

---

## Dataset Governance, Audit & Leakage-Free Splits

![Audited Dataset Balance and Locked Splits](docs/images/dataset_splits_and_audit.png)

Key audit findings from [docs/dataset_audit_report.md](docs/dataset_audit_report.md) and [docs/dataset_card.md](docs/dataset_card.md):
- **Single-file pinning:** The upstream Hugging Face dataset repository hosts three overlapping CSVs (~61.8k combined rows). SmartSupport AI pins `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (`28,587` rows total; **`16,338` English** rows, SHA-256 verified).
- **Strict leakage exclusion:** `answer` (`99.98%` populated post-resolution agent response), `version`, `type`, and post-triage `tag_1..tag_8` are excluded from inference inputs (`subject` + `body` only).
- **Near-duplicate cluster grouping:** Even with `0` exact text duplicates in English, TF-IDF cosine similarity (`>= 0.90`) identified **255 near-duplicate clusters spanning 542 rows**. Connected components grouped rows into **`16,059` cluster IDs** before splitting via `StratifiedGroupKFold(n_splits=7, random_state=42)` (`11,669` train / `2,335` val / `2,334` test) with zero cluster leakage.
- **Target honesty:** Zero timestamp or SLA breach columns exist, so SLA risk is computed via deterministic business rules (`src/smartsupport/services/sla_rules.py`). Only `high`, `medium`, and `low` priority classes exist (no fabricated `critical` class).

---

## Measured 5-Model Ladder Results

![5-Model Ladder Quality and Latency Comparison](docs/images/model_ladder_benchmark.png)

All 5 architectures were evaluated on the exact same locked `StratifiedGroupKFold` validation (`2,335`) and test (`2,334`) splits in [docs/model_card.md](docs/model_card.md):

| Task | Model | Val Macro-F1 | Test Macro-F1 | Test Acc | Top / Min Recall | p95 Latency | Size | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `queue` | `tfidf_linear_svm` | **0.6385** | **0.6596** | **0.6354** | 0.4237 (min class) | 38.60 ms | 10.83 MB | **`@champion` (`v7`)** |
| `queue` | `tfidf_logreg` | 0.5775 | 0.6010 | 0.5707 | **0.4806** (min class) | **4.05 ms** | **4.72 MB** | `@challenger` (`v6`) |
| `queue` | `minilm_logreg` | 0.2953 | 0.3048 | 0.3093 | 0.1503 (min class) | 185.82 ms | 86.72 MB | Rejected (`v8`) |
| `queue` | `distilbert_pytorch` (80 CPU steps) | 0.1476 | 0.1545 | 0.3466 | 0.0000 (min class) | 430.69 ms | 256.13 MB | Rejected (`v4`) |
| `queue` | `distilbert_onnx` | 0.1476 | 0.1545 | 0.3466 | 0.0000 (min class) | 232.07 ms | 256.25 MB | Rejected (`v5`) |
| `priority` | `tfidf_linear_svm` | **0.6356** | 0.6181 | **0.6461** | **0.7233** (high priority) | 15.47 ms | 4.41 MB | **`@champion` (`v7`)** |
| `priority` | `tfidf_logreg` | **0.6356** | **0.6236** | 0.6324 | 0.6803 (high priority) | **4.01 ms** | **2.58 MB** | `@challenger` (`v6`) |
| `priority` | `minilm_logreg` | 0.4330 | 0.4241 | 0.4297 | 0.4906 (high priority) | 169.76 ms | 86.70 MB | Rejected (`v8`) |
| `priority` | `distilbert_pytorch` (50 CPU steps) | 0.2242 | 0.2094 | 0.4075 | 0.0287 (high priority) | 478.51 ms | 256.11 MB | Rejected (`v4`) |
| `priority` | `distilbert_onnx` | 0.2242 | 0.2094 | 0.4075 | 0.0287 (high priority) | 287.06 ms | 256.23 MB | Rejected (`v5`) |

**Why the Promotion Gate Kept Calibrated TF-IDF + Linear SVM:**
1. Under CPU-only compute constraints, Platt-calibrated `CalibratedClassifierCV(LinearSVC)` (`40,000` unigram/bigram TF-IDF features) trained in `8.9–13.9s`, reached **`0.6596` queue macro-F1** and **`72.33%` high-priority recall**, and served in **`15.5–38.6 ms` p95** under **`11 MB`**.
2. Frozen `all-MiniLM-L6-v2` embeddings compressed narrow domain vocabulary (`Technical Support` vs `IT Support` vs `Product Support`) and added ~`150+ ms` latency without beating TF-IDF.
3. CPU-budgeted DistilBERT (`0.055–0.11` epochs) failed the macro-F1, recall, and `250 ms` latency gates (`evaluate_promotion_gate`), proving why accuracy or "deploying a transformer" alone should never drive promotion. ONNX Runtime export still verified **`0.0` max absolute logit difference** and cut single-ticket CPU p50 latency roughly in half (`346.1 -> 160.8 ms` on queue, `403.8 -> 245.0 ms` on priority).

---

## Enterprise API Endpoints, Security & Responsible AI

- **Operational & Readiness Endpoints:**
  - `GET /health` — minimal liveness probe (`{"status": "ok"}`)
  - `GET /ready` — readiness check (`200` when both queue and priority champions are loaded; `503` `models_not_ready` otherwise)
  - `GET /model-info`, `GET /metrics/summary` (strips raw ticket text unconditionally), `GET /feedback/export` — protected by `SMARTSUPPORT_ADMIN_KEY` (falls back to `SMARTSUPPORT_API_KEY` only when `SMARTSUPPORT_ADMIN_KEY` is unset)
- **Inference & Feedback Endpoints:**
  - `POST /predict`, `POST /predict/batch`, `POST /predict/csv` (bounded chunked read `SMARTSUPPORT_CSV_MAX_BYTES=524288`, max `SMARTSUPPORT_CSV_MAX_ROWS=50`, per-row error list, `truncated`, `total_rows_seen`)
  - `POST /feedback` — validates `corrected_queue` and `corrected_priority` against active champion labels (`422` `invalid_feedback_label`)
- **Hardening & Responsible AI:**
  - Consistent structured JSON error envelope: `{"error": {"code": ..., "message": ..., "details": ...}}`
  - Explicit CORS origin allowlist (wildcards stripped by default) + sliding-window per-client `InMemoryRateLimiter`
  - XSS-escaped dashboard DOM rendering (`escapeHtml` / `textContent`)
  - Deterministic local PII redaction (or Azure AI Language `F0`) **before** persisting to SQLite/PostgreSQL or structured logs
  - Calibrated human-review thresholds (`queue < 0.45`, `priority < 0.52`) + statistical PSI drift monitoring (`src/smartsupport/monitoring/drift.py`)

---

## Project Structure

```text
├── src/smartsupport/
│   ├── api/            # FastAPI app, schemas, rate-limiting/admin auth, XSS-safe dashboard
│   ├── data/           # Checksum download, schema/leakage audit, leakage-free StratifiedGroupKFold
│   ├── modeling/       # TF-IDF baselines, MiniLM, DistilBERT, ONNX export, HF bundle exporter & loader
│   ├── mlops/          # MLflow experiment/registry helpers & multi-metric promotion gate
│   ├── monitoring/     # Population Stability Index (PSI) drift baseline & reporting
│   ├── services/       # Azure AI Language / local PII redaction, rule-based SLA risk, draft stub
│   ├── storage/        # SQLAlchemy prediction & feedback repository (SQLite / PostgreSQL)
│   └── demo.py         # Pure-Python helpers backing streamlit_app.py
├── scripts/            # CLI entrypoints for download, audit, splits, training, export, gate, drift, API
├── tests/              # Pytest suite (audit, splits, MLOps/drift, HF bundle/SHA-256, API safety, demo)
├── docs/               # Architecture, dataset/model cards, audit report, interview guide, README figures
├── infra/azure/        # Bicep IaC (Azure ML, AI Language F0, Container Apps scale-to-zero) & cleanup script
├── notebooks/          # Databricks Free Edition Bronze/Silver/Gold Delta + Unity Catalog + MLflow notebook
├── streamlit_app.py    # Public Streamlit Community Cloud demo entrypoint
└── requirements.txt    # Slim Python 3.12 Streamlit runtime dependencies
```

---

## Documentation & Interview Prep

- **System Architecture & Request Lifecycle:** [docs/architecture.md](docs/architecture.md)
- **Dataset Audit Report & Card:** [docs/dataset_audit_report.md](docs/dataset_audit_report.md) · [docs/dataset_card.md](docs/dataset_card.md)
- **Model Card & Slice Metrics:** [docs/model_card.md](docs/model_card.md)
- **Technical Interview Study Guide & Q&A:** [docs/interview_guide.md](docs/interview_guide.md)

---

## Quickstart

### 1. Install Dependencies (`uv`, Python 3.12)

```bash
uv sync --extra dev --extra api --extra train
```

### 2. Download, Audit & Lock Splits

```bash
uv run python scripts/download_data.py
uv run python scripts/run_audit.py --language en --update-docs
uv run python scripts/prepare_splits.py --language en
```

### 3. Train Model Ladder & Export Portable HF Bundle

```bash
uv run python scripts/train_ladder.py --models tfidf_logreg tfidf_linear_svm minilm_logreg
uv run python scripts/export_hf_bundle.py
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Serve FastAPI & Enterprise Dashboard

```bash
uv run python scripts/run_api.py
# Open http://127.0.0.1:8000 for the operations UI or http://127.0.0.1:8000/docs for Swagger
```

### 5. Run Tests, Linter, Promotion Gate & Drift Report

```bash
uv run ruff check src scripts tests streamlit_app.py
uv run pytest -v
uv run python scripts/evaluate_gate.py --task queue
uv run python scripts/evaluate_gate.py --task priority
uv run python scripts/run_drift_report.py
```

---

## Public Demo Deployment — Streamlit Community Cloud

- **Default public Hugging Face repo:** `Adnan014/smartsupport-ai-ticket-classifier`
- **Pinned commit SHA (`SMARTSUPPORT_MODEL_REVISION`):** `4333cdb8dc4af612fda0720568daba1e94d951b9`
- **No secrets required:** The model repository is public (`HF_TOKEN` is unnecessary and never embedded in code).
- **Integrity verification:** `champions.json` and both `model.joblib` files are downloaded from the pinned revision and SHA-256 verified before `joblib.load`.
- **Offline fallback:** Set `SMARTSUPPORT_USE_LOCAL_BUNDLE=true` (or run offline when `dist/hf-model/champions.json` exists locally) to load local champions with the same SHA-256 verification.

### Deploying to Streamlit Community Cloud

1. Push the repository (including `streamlit_app.py`, `requirements.txt`, `.streamlit/config.toml`, `src/`, and `reports/`) to GitHub (never commit `.env` or raw datasets).
2. In Streamlit Community Cloud, click **New app** and select:
   - **Repository:** `shaikhadnan0123/SmartSupport-AI` (branch `main`)
   - **Main file path:** `streamlit_app.py`
   - **Advanced settings -> Python version:** `3.12` (matches pinned `scikit-learn==1.10.0` / `joblib==1.6.0`)
3. *(Optional)* Override `SMARTSUPPORT_MODEL_REPO` or `SMARTSUPPORT_MODEL_REVISION` in Streamlit **App settings -> Secrets** only if testing another Hugging Face revision.
4. Click **Deploy** and verify every tab using the checklist below.

To run the Streamlit demo locally (in an environment with `streamlit` installed):

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### Streamlit Demo Manual Test Checklist

- [ ] **PII Warning Banner:** Confirm `Portfolio demo — do not enter real customer PII.` is visible at the top of the page.
- [ ] **Pinned Model Verification:** Confirm the status bar shows `Adnan014/smartsupport-ai-ticket-classifier` at revision `4333cdb8dc4a` (or offline local bundle fallback during local testing).
- [ ] **Tab 1 — Live Ticket Triage:** Run `VPN Outage + PII Sample`, verify queue, priority, human-review status, rule-based SLA risk (`rule_based_transparent`), sentiment/key phrases, and redacted PII (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_IP]`). Test the ambiguous sample to confirm human review triggers.
- [ ] **Tab 2 — Batch CSV:** Download the sample CSV, upload it, and verify predictions + redacted text + `Download Batch Results CSV`. Test malformed/`>50`-row CSVs to verify per-row errors, truncation flag (`total_rows_seen`), and `<= 512 KB` rejection.
- [ ] **Tab 3 — Model Card & Leaderboard:** Confirm dataset attribution (`Tobi-Bueck/customer-support-tickets`, `CC BY-NC 4.0`), split counts (`16,338` total / `11,669` train / `2,335` val / `2,334` test), and the 10-row model ladder match `reports/` JSON files.
- [ ] **Tab 4 — Operations & Feedback:** Confirm the non-durable storage notice appears, pick a `prediction_id`, test dropdowns restricted to champion labels, save a correction, and verify `Download Feedback CSV`.
- [ ] **XSS Safety Check:** Submit `<script>alert(1)</script>` in subject/body and confirm literal plain-text rendering with zero script execution.

---

## Cloud & Cost-Control Architecture (Free-First)

- **Azure Infrastructure ([infra/azure/main.bicep](infra/azure/main.bicep)):** Azure ML Workspace (MLflow backend/registry only), Azure AI Language (`F0` free tier, 5,000 text records/month), and Azure Container Apps Consumption (`minReplicas: 0` scale-to-zero). Teardown commands for cost-trap resources live in [infra/azure/cleanup_cost_traps.ps1](infra/azure/cleanup_cost_traps.ps1).
- **Azure OpenAI Draft Adapter ([src/smartsupport/services/draft_adapter.py](src/smartsupport/services/draft_adapter.py)):** Disabled by default (`ENABLE_AZURE_OPENAI=false`) with zero unverified LLM claims.
- **Databricks Free Edition Mirror ([notebooks/databricks_free_edition_delta_mlflow.py](notebooks/databricks_free_edition_delta_mlflow.py)):** PySpark Bronze/Silver/Gold Delta Lake + Unity Catalog + MLflow reference notebook (explicitly scoped to Databricks Free Edition).

---

## Attribution & License Notice

Dataset [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`) is licensed under **CC BY-NC 4.0**. Used strictly for non-commercial learning, MLOps demonstration, and technical portfolio evaluation; raw CSV files are excluded from Git.
