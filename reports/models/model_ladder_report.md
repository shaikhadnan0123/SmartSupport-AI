# SmartSupport AI — Model Ladder & Promotion Report

| Task | Model | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | Top/Min Recall | p95 Latency (ms) | Size (MB) | Train (s) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `priority` | `tfidf_logreg` | 0.6356 | 0.6441 | 0.6236 | 0.6324 | 0.6803 | 4.01 | 2.58 | 9.0 | Challenger |
| `priority` | `tfidf_linear_svm` | 0.6356 | 0.6617 | 0.6181 | 0.6461 | 0.7233 | 15.47 | 4.41 | 8.9 | **Champion** |
| `priority` | `minilm_logreg` | 0.4330 | 0.4385 | 0.4241 | 0.4297 | 0.4906 | 169.76 | 86.70 | 9.0 | Challenger |
| `priority` | `distilbert_pytorch` | 0.2242 | 0.4171 | 0.2094 | 0.4075 | 0.0287 | 478.51 | 256.11 | 1823.8 | Challenger |
| `priority` | `distilbert_onnx` | 0.2242 | 0.4171 | 0.2094 | 0.4075 | 0.0287 | 287.06 | 256.23 | 7.5 | Challenger |
| `queue` | `tfidf_logreg` | 0.5775 | 0.5572 | 0.6010 | 0.5707 | 0.4806 | 4.05 | 4.72 | 20.3 | Challenger |
| `queue` | `tfidf_linear_svm` | 0.6385 | 0.6270 | 0.6596 | 0.6354 | 0.4237 | 38.60 | 10.83 | 13.9 | **Champion** |
| `queue` | `minilm_logreg` | 0.2953 | 0.3015 | 0.3048 | 0.3093 | 0.1503 | 185.82 | 86.72 | 6.8 | Challenger |
| `queue` | `distilbert_pytorch` | 0.1476 | 0.3328 | 0.1545 | 0.3466 | 0.0000 | 430.69 | 256.13 | 1982.2 | Challenger |
| `queue` | `distilbert_onnx` | 0.1476 | 0.3328 | 0.1545 | 0.3466 | 0.0000 | 232.07 | 256.25 | 7.1 | Challenger |

## Champion Selection Decisions

- **`queue` champion:** `tfidf_linear_svm` (MLflow v7, run `c1220e6f6041435f896a0d6ce012253a`)
- **`priority` champion:** `tfidf_linear_svm` (MLflow v7, run `3284c09a297b4148bbb7cd06ad44e666`)
