# SmartSupport AI — System Architecture

## End-to-End MLOps & Inference Architecture

```mermaid
flowchart LR
    subgraph Data["1. Data & Governance (Local / Databricks Mirror)"]
        HF["Hugging Face Hub\nTobi-Bueck/customer-support-tickets\n(CC BY-NC 4.0)"] --> DL["scripts/download_data.py\nSHA-256 + Manifest"]
        DL --> AUD["scripts/run_audit.py\nLeakage, Duplicates, Balance"]
        AUD --> SPL["scripts/prepare_splits.py\nStratifiedGroupKFold by Near-Dup Cluster"]
    end

    subgraph Train["2. Model Ladder & MLflow Registry"]
        SPL --> M1["TF-IDF + LogReg"]
        SPL --> M2["TF-IDF + Calibrated LinearSVM"]
        SPL --> M3["MiniLM + LogReg"]
        SPL --> M4["DistilBERT (HF Trainer + PyTorch)"]
        M4 --> M5["DistilBERT ONNX Export"]
        M1 & M2 & M3 & M4 & M5 --> MLF["MLflow Tracking & Registry\n(SQLite Local / Azure ML Backend)\n@champion & @challenger aliases"]
        MLF --> GATE["Promotion Gate\nmacro-F1, high-priority recall,\np95 latency, model size"]
    end

    subgraph Serve["3. Serving Layers (Enterprise FastAPI + Public Streamlit Demo)"]
        CLIENT["Operations UI / REST Clients / CSV"] --> API["FastAPI (/predict, /predict/batch, /predict/csv, /feedback)\nAPI Key + Admin Auth + Rate Limit + Structured Errors"]
        ST["Streamlit Cloud Public Demo\n(streamlit_app.py -> Pinned HF Revision + SHA-256)"] --> PII
        GATE --> API
        API --> PII["PII Redaction & Enrichment\n(Azure AI Language F0 or Local Fallback)"]
        PII --> SLA["Rule-Based SLA Risk Scorer\n(Transparent, zero fake ML)"]
        API --> OAI["Azure OpenAI Draft Adapter\n(Disabled by Default)"]
        PII --> DB[("SQLite / PostgreSQL\nRedacted Logs + Agent Feedback")]
        DB --> DRIFT["Drift Monitor (PSI)\nscripts/run_drift_report.py"]
        DB --> RETRAIN["Feedback Export -> Future Retraining"]
    end
```

## Request Lifecycle (`POST /predict`)

1. **Validation & Security:** Pydantic validates `subject`, `body`, and `ticket_age_hours`; `X-API-Key` (`SMARTSUPPORT_API_KEY` optional for public demo), separate `SMARTSUPPORT_ADMIN_KEY` for `/metrics/summary`, `/model-info`, `/feedback/export`, and per-client sliding-window rate limiting protect every route.
2. **Model Inference:** Active `@champion` models predict `queue` and `priority` plus calibrated confidence probabilities.
3. **Human-Review Gate:** Any prediction with `queue_confidence < 0.45` or `priority_confidence < 0.52` sets `needs_human_review = true` with explicit reasons.
4. **PII Redaction Before Logging:** Azure AI Language (`USE_AZURE_LANGUAGE=true`) or the deterministic local redactor masks emails, phones, IPs, and account numbers **before** writing to SQLite/PostgreSQL or application logs.
5. **Sentiment, Key Phrases & Rule-Based SLA:** Extracts tone and key phrases, then computes explainable SLA risk (`risk_score`, `risk_level`, `target_response_hours`) from priority, queue sensitivity, age, and sentiment.
6. **Traceability & Feedback Loop:** Every response returns a `prediction_id` and `queue_model_version` / `priority_model_version`; agents submit corrections via `POST /feedback` for retraining capture.
