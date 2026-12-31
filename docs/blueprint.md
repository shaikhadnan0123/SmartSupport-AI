# SmartSupport AI — Enterprise Ticket Intelligence & MLOps Platform

**Purpose:** Turn the existing SmartSupport idea into one flagship project covering MLflow, Hugging Face, Azure ML, Azure AI services, Databricks concepts, APIs, monitoring, and CI/CD — without paying for unnecessary cloud compute.

**Important framing:** Treat senior JD targets (5–8 years) as a skill map for junior AI/ML Engineer roles, not as a claim of 5–8 years, production Azure OpenAI, or production Azure Databricks experience.

## 1. System Scope

SmartSupport AI receives a support ticket and returns:

- **Category / queue** — where the ticket should be routed
- **Priority** — supported priority levels confirmed by the dataset audit
- **SLA risk flag** — ML-based only if real time/resolution fields exist; otherwise an honest, transparent rule-based risk score
- **Confidence** — with human-review flagging when confidence is below a chosen threshold
- **PII flag and redacted text** — redacted before anything is logged
- **Sentiment and key phrases** — through Azure AI Language free tier, with a local fallback
- **Model version** — traceable to an MLflow run and registered model version
- **Feedback capture** — agent corrections stored as future retraining candidates

## 2. Model Ladder

Compare all models on the same locked split and log every run in MLflow:

1. **TF-IDF + Logistic Regression** — fast, explainable baseline
2. **TF-IDF + Linear SVM** — strong linear text baseline (calibrated if probabilities are needed)
3. **MiniLM embeddings + Logistic Regression** — `all-MiniLM-L6-v2`
4. **DistilBERT fine-tuned with Hugging Face Trainer + PyTorch**
5. **ONNX export of the best transformer** — size and CPU latency comparison vs PyTorch

**Promotion rule:** Promote only on macro-F1, critical/high-priority recall, latency, and model size — never accuracy alone.

## 3. Dataset Audit Rules (First Step)

Start with the dataset audit only. No Azure signup, no DistilBERT code, and no class locking until the data, license, leakage, and label balance are checked:

- Primary candidate: `Tobi-Bueck/customer-support-tickets` (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`), **CC BY-NC 4.0**
- Backup candidate: Bitext customer-support dataset
- Audit checklist: row count, language split, nulls, exact & near-duplicates, label counts & imbalance, text length distribution & truncation, leakage columns (`answer`, tags, timestamps), license & attribution, locked stratified split, dataset SHA-256 hash.

## 4. Five-Week Plan

- **Week 1:** Dataset audit + TF-IDF baselines + local MLflow
- **Week 2:** MiniLM + DistilBERT + ONNX + model registry
- **Week 3:** FastAPI + Docker + GitHub Actions CI + drift/feedback logging
- **Week 4:** Azure ML + Azure AI Language + Container Apps (scale to zero) + Databricks Free Edition
- **Week 5:** Documentation, architecture diagram, demo video, interview defence
