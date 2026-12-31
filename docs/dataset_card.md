# Dataset Card — SmartSupport AI (`Tobi-Bueck/customer-support-tickets`)

## Provenance & Licensing

- **Source:** [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (Hugging Face Hub commit `ddf1c81a5475992c4fa6752bf1e8b4e31f07bbeb`, DOI `10.57967/hf/6184`)
- **Exact Audited File:** `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (`24.792 MB`, SHA-256 `f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0`)
- **License:** **CC BY-NC 4.0** (Attribution-NonCommercial 4.0 International)
- **Usage Scope:** Strictly non-commercial learning, MLOps evaluation, and portfolio demonstration. Raw CSV files remain gitignored under `data/raw/`.

> **Important Repository Finding:** The upstream Hugging Face repo hosts three CSV files (`aa_dataset-tickets-multi-lang-5-2-50-version.csv`, `dataset-tickets-german_normalized_50_5_2.csv`, and `dataset-tickets-multi-lang-4-20k.csv`), totaling ~61.8k rows if loaded blindly together. We explicitly downloaded and audited `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (`28,587` rows) to prevent cross-version duplication.

## Audited Dataset Composition

- **Full File Language Split (`28,587` rows):**
  - English (`en`): `16,338` rows (`57.15%`)
  - German (`de`): `12,249` rows (`42.85%`)
- **Primary Modeling Slice (`en`, `16,338` rows):**
  - **Inputs used:** `subject` (present in `84.04%`, missing in `15.96%` / `2,607` rows) + `body` (`100.00%` present)
  - **Excluded for leakage / intake realism:** `answer` (`99.98%` populated post-resolution agent response), `version` (`400`, `52`, `51`), `type` (`Incident`/`Request`/`Problem`/`Change`), and `tag_1..tag_8` (`886` unique tags, avg `4.7`/row)
  - **Near-duplicates:** `0` exact text duplicates in `en`, but `255` TF-IDF near-duplicate clusters (`>= 0.90` cosine) covering `542` rows -> mitigated via `StratifiedGroupKFold` grouped by near-duplicate cluster.

## Target Distributions (`en`)

- **`queue` (10 classes, `20.07x` imbalance):** `Technical Support` (`28.99%`), `Product Support` (`18.81%`), `Customer Service` (`14.75%`), `IT Support` (`11.89%`), `Billing and Payments` (`9.76%`), `Returns and Exchanges` (`5.02%`), `Service Outages and Maintenance` (`4.06%`), `Sales and Pre-Sales` (`3.14%`), `Human Resources` (`2.13%`), `General Inquiry` (`1.44%`).
- **`priority` (3 classes, `1.96x` imbalance):** `medium` (`40.51%`), `high` (`38.84%`), `low` (`20.65%`). **No `critical` priority class exists.**
- **Timestamps / SLA fields:** None (`0` timestamp or SLA breach columns). SLA risk is implemented honestly via deterministic business rules.

## Limitations & Responsible AI Considerations

- `3.17%` (`518` rows) contain template/placeholder tokens (`<br>`, `<tel_num>`, `<acc_num>`, `<name>`, `<email>`), indicating synthetic/pre-masked tickets; results demonstrate engineering rigor rather than production enterprise accuracy.
- Because `subject` is missing in `15.96%` of English tickets, model evaluation includes explicit slice metrics comparing `subject_present` vs `subject_missing`.
