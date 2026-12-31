# SmartSupport AI — Enterprise Ticket Intelligence & MLOps Platform

An end-to-end enterprise ticket triage and MLOps platform built with **scikit-learn, PyTorch, Hugging Face Transformers, ONNX Runtime, MLflow, FastAPI, SQLAlchemy, Docker, GitHub Actions, Azure (ML / AI Language / Container Apps), and Databricks Free Edition**.

Every claim, split, and metric in this repository is backed by reproducible local runs on [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`, **CC BY-NC 4.0**).

## Key Capabilities

- **Queue & Priority Classification:** Predicts routing `queue` (10 classes) and `priority` (`low`, `medium`, `high`) with calibrated confidence scores.
- **Human-Review Gating:** Flags low-confidence predictions (`queue < 0.45`, `priority < 0.52`, calibrated from validation correctness separation) for agent triage rather than silent auto-routing.
- **Transparent Rule-Based SLA Risk:** Honest deterministic scoring from predicted priority, queue sensitivity, ticket age, and sentiment (no fabricated ML SLA classifier, since the audited dataset has zero timestamps).
- **PII Redaction Before Logging:** Azure AI Language (`F0` free tier) when enabled, with automatic deterministic local regex/placeholder redaction so raw PII never reaches logs or SQLite/PostgreSQL storage.
- **Sentiment & Key Phrases:** Extracted via Azure AI Language or deterministic local fallback.
- **Model Version Traceability & Agent Feedback:** Every prediction returns a `prediction_id` and MLflow model versions (`queue_model_version`, `priority_model_version`); `POST /feedback` captures agent corrections for retraining.
- **Monitoring & MLOps Gates:** PSI drift reporting (`scripts/run_drift_report.py`), multi-metric promotion gate (`scripts/evaluate_gate.py` — macro-F1, recall, p95 latency, model size), and instant MLflow alias rollback (`@champion` / `@previous`).

## Measured Model Ladder Results (`en`, Locked `StratifiedGroupKFold` Splits)

Dataset: `16,338` English tickets grouped by `16,059` TF-IDF near-duplicate clusters (`11,669` train / `2,335` val / `2,334` test). See [docs/dataset_card.md](docs/dataset_card.md) and [docs/model_card.md](docs/model_card.md) for full details.

| Task | Model | Val Macro-F1 | Test Macro-F1 | Test Acc | Top/Min Recall | p95 Latency | Size | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `queue` | `tfidf_linear_svm` | **0.6385** | **0.6596** | **0.6354** | 0.4237 | 38.60 ms | 10.83 MB | **`@champion`** |
| `queue` | `tfidf_logreg` | 0.5775 | 0.6010 | 0.5707 | **0.4806** | **4.05 ms** | **4.72 MB** | `@challenger` |
| `queue` | `minilm_logreg` | 0.2953 | 0.3048 | 0.3093 | 0.1503 | 185.82 ms | 86.72 MB | Rejected |
| `queue` | `distilbert_pytorch` (80 CPU steps) | 0.1476 | 0.1545 | 0.3466 | 0.0000 | 430.69 ms | 256.13 MB | Rejected |
| `queue` | `distilbert_onnx` | 0.1476 | 0.1545 | 0.3466 | 0.0000 | 232.07 ms | 256.25 MB | Rejected |
| `priority` | `tfidf_linear_svm` | **0.6356** | 0.6181 | **0.6461** | **0.7233** | 15.47 ms | 4.41 MB | **`@champion`** |
| `priority` | `tfidf_logreg` | **0.6356** | **0.6236** | 0.6324 | 0.6803 | **4.01 ms** | **2.58 MB** | `@challenger` |
| `priority` | `minilm_logreg` | 0.4330 | 0.4241 | 0.4297 | 0.4906 | 169.76 ms | 86.70 MB | Rejected |
| `priority` | `distilbert_pytorch` (50 CPU steps) | 0.2242 | 0.2094 | 0.4075 | 0.0287 | 478.51 ms | 256.11 MB | Rejected |
| `priority` | `distilbert_onnx` | 0.2242 | 0.2094 | 0.4075 | 0.0287 | 287.06 ms | 256.23 MB | Rejected |

## Documentation & Interview Prep

- **System Architecture & Request Lifecycle:** [docs/architecture.md](docs/architecture.md)
- **Dataset Audit Report:** [docs/dataset_audit_report.md](docs/dataset_audit_report.md) & [docs/dataset_card.md](docs/dataset_card.md)
- **Model Card & Slice Metrics:** [docs/model_card.md](docs/model_card.md)
- **Technical Interview Study Guide & Q&A:** [docs/interview_guide.md](docs/interview_guide.md)

## Quickstart

### 1. Install Dependencies (`uv`, Python 3.12)

```bash
uv sync --extra dev --extra train --extra api --extra azure
```

### 2. Download, Audit & Lock Splits

```bash
uv run python scripts/download_data.py
uv run python scripts/run_audit.py --language en --update-docs
uv run python scripts/prepare_splits.py --language en
```

### 3. Train Model Ladder & Inspect MLflow

```bash
uv run python scripts/train_ladder.py --models tfidf_logreg tfidf_linear_svm minilm_logreg
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Serve FastAPI & Interactive Dashboard

```bash
uv run python scripts/run_api.py
# Open http://localhost:8000 for the interactive UI or http://localhost:8000/docs for Swagger
```

### 5. Run Tests, Linter, Promotion Gate & Drift Report

```bash
uv run ruff check src scripts tests streamlit_app.py
uv run pytest -v
uv run python scripts/evaluate_gate.py --task queue
uv run python scripts/evaluate_gate.py --task priority
uv run python scripts/run_drift_report.py
```

## Public Demo Deployment — Streamlit Community Cloud

SmartSupport AI separates its **public portfolio demo** from its **enterprise API layer**:

- **FastAPI (`src/smartsupport/api/app.py`):** Enterprise REST API with `/health`, `/ready`, admin-key protection on `/metrics/summary`, `/model-info`, and `/feedback/export`, bounded CSV upload, explicit CORS, structured JSON errors, and persistent SQLite/PostgreSQL logging.
- **Streamlit (`streamlit_app.py`):** Free public interactive demo powered by the slim dependencies in [requirements.txt](requirements.txt) (pins Python 3.12-compatible `scikit-learn==1.10.0` and `joblib==1.6.0`; excludes `torch`, `transformers`, `sentence-transformers`, `onnxruntime`, `mlflow`, and Azure SDKs).

### Model Loading & Offline Fallback

- **Default public Hugging Face repo:** `Adnan014/smartsupport-ai-ticket-classifier`
- **Pinned commit SHA (`SMARTSUPPORT_MODEL_REVISION`):** `4333cdb8dc4af612fda0720568daba1e94d951b9`
- **No secrets required:** The model repo is public, so `HF_TOKEN` is unnecessary and never embedded in code.
- **Integrity verification:** `champions.json` and both `model.joblib` files are downloaded from the pinned revision and SHA-256 verified before `joblib.load`.
- **Offline fallback:** Set `SMARTSUPPORT_USE_LOCAL_BUNDLE=true` (or run offline when `dist/hf-model/champions.json` exists locally) to load exported local champions with the same SHA-256 check.

### Deploying to Streamlit Community Cloud

1. Push the repository (including `streamlit_app.py`, `requirements.txt`, `.streamlit/config.toml`, `src/`, and `reports/`) to GitHub (never commit `.env` or raw datasets).
2. In Streamlit Community Cloud, click **New app** and select:
   - **Repository:** `shaikhadnan0123/SmartSupport-AI` (branch `main`)
   - **Main file path:** `streamlit_app.py`
   - **Advanced settings -> Python version:** `3.12` (required to match `scikit-learn==1.10.0` / `joblib==1.6.0`)
3. *(Optional)* Override `SMARTSUPPORT_MODEL_REPO` or `SMARTSUPPORT_MODEL_REVISION` in Streamlit **App settings -> Secrets** only if testing a different Hugging Face revision. Keep `HF_TOKEN` unset for public repos.
4. Click **Deploy** and verify every tab using the checklist below.

To test the Streamlit app locally after installing `streamlit`:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

### Streamlit Demo Manual Test Checklist

- [ ] **PII Warning Banner:** Confirm `Portfolio demo — do not enter real customer PII.` is visible at the top of the page.
- [ ] **Pinned Model Verification:** Confirm the status bar shows `Adnan014/smartsupport-ai-ticket-classifier` at revision `4333cdb8dc4a` (or offline local bundle fallback during local testing).
- [ ] **Tab 1 — Live Ticket Triage:** Run the `VPN Outage + PII Sample`, verify queue, priority, human-review status, rule-based SLA risk (`rule_based_transparent`), sentiment/key phrases, and confirm PII is redacted (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_IP]`, `[REDACTED_ACCOUNT]`). Test the ambiguous sample to confirm low-confidence human review triggers.
- [ ] **Tab 2 — Batch CSV:** Download the sample CSV, upload it, and verify predictions + redacted text + `Download Batch Results CSV`. Upload a malformed/oversized or `>50`-row CSV to confirm per-row error reporting, truncation flag (`total_rows_seen`), and clean `<= 512 KB` rejection without a traceback.
- [ ] **Tab 3 — Model Card & Leaderboard:** Confirm dataset attribution (`Tobi-Bueck/customer-support-tickets`, `CC BY-NC 4.0`), split counts (`16,338` total / `11,669` train / `2,335` val / `2,334` test), and the 10-row model ladder match `reports/` JSON files.
- [ ] **Tab 4 — Operations & Feedback:** Confirm the non-durable storage notice appears, pick a logged `prediction_id`, test queue & priority dropdowns strictly limited to champion labels, save a correction, and verify `Download Feedback CSV` downloads valid rows (and refresh clears session state as expected).
- [ ] **XSS Safety Check:** Submit `<script>alert(1)</script>` in subject/body and confirm it renders as literal plain text with no script execution.

## Cloud & Cost-Control Architecture (Free-First)

- **Azure Infrastructure ([infra/azure/main.bicep](infra/azure/main.bicep)):** Azure ML Workspace (MLflow backend/registry only), Azure AI Language (`F0` free tier, 5,000 records/month), and Azure Container Apps Consumption (`minReplicas: 0` scale-to-zero). Cost-trap teardown commands live in [infra/azure/cleanup_cost_traps.ps1](infra/azure/cleanup_cost_traps.ps1).
- **Azure OpenAI Draft Adapter ([src/smartsupport/services/draft_adapter.py](src/smartsupport/services/draft_adapter.py)):** Disabled by default (`ENABLE_AZURE_OPENAI=false`).
- **Databricks Free Edition Mirror ([notebooks/databricks_free_edition_delta_mlflow.py](notebooks/databricks_free_edition_delta_mlflow.py)):** PySpark Bronze/Silver/Gold Delta Lake + Unity Catalog + MLflow reference notebook (explicitly scoped to Databricks Free Edition).

## Attribution & License Notice

Dataset [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`) is licensed under **CC BY-NC 4.0**. Used strictly for non-commercial learning and portfolio evaluation; raw CSV files are excluded from Git.
