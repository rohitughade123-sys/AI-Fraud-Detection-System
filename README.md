# AI Fraud Detection System (PaySim v2.0)

An end-to-end, reproducible fraud detection web application, REST API, and explainable ML pipeline upgraded from the original prototype to a **PaySim 5,000-row stratified benchmark** with **SHAP per-transaction explainability**, **batch CSV scoring**, and a **modern fintech dashboard**.

> **Honest Data Disclosure:** This project is trained on **PaySim**, a *simulated* mobile-money transaction dataset generated from aggregated patterns of real financial logs ([Kaggle: `ealaxi/paysim1`](https://www.kaggle.com/datasets/ealaxi/paysim1) · [arXiv:1709.08945](https://arxiv.org/abs/1709.08945)). It is **not** a dataset of actual individual bank transactions. License on Kaggle: **CC BY-SA 4.0**.

---

## Key Features

- **Reproducible Streaming Sampler (`prepare_paysim_sample.py`)** — Streams the 493 MB (6.36M-row) PaySim CSV directly in chunks without storing the full file on disk, using per-stratum reservoir sampling (`seed=42`) to produce an exact **5,000-row stratified sample**.
- **Leakage-Aware ML Pipeline (`train_model.py` + `fraud_pipeline.py`)** — Evaluates Logistic Regression (baseline), Random Forest, XGBoost, Isolation Forest (fit strictly on legitimate training rows), and Soft-Voting Ensemble (kept *only* if validation PR-AUC improves).
- **SHAP Explainability** — Every single prediction displays genuine per-transaction SHAP feature contributions showing which signals pushed fraud risk **up** or **down**.
- **Modern Fintech Flask Dashboard (`app.py`)** —
  - KPI telemetry (analyzed transactions, flagged suspicious, detection rate, selected model PR-AUC)
  - Risk distribution & transaction-type charts (Chart.js)
  - Interactive transaction form with **one-click demo presets** and optional ground-truth label comparison
  - **Batch CSV upload** (up to 5 MB / 10,000 rows) with strict validation, ground-truth metrics when `isFraud` is present, and **formula-injection-safe CSV export**
  - Filterable transaction history & full Model Metrics page with ROC/PR curves, confusion matrices, and feature importances
- **JSON REST API** — `GET /api/health`, `GET /api/model-info`, `POST /api/predict`
- **Updated Legacy Tkinter GUI (`app_tkinter.py`)** — Reuses `fraud_pipeline.py` with consistent preprocessing and SHAP explanations.
- **Security Hardening** — `FLASK_DEBUG=false` by default, strict server-side numeric/enum/range validation, escaped template rendering, security headers (`nosniff`, `DENY`, `same-origin`), allowlisted chart serving, upload size & row limits, and sanitized CSV downloads.

---

## Architecture

```text
prepare_paysim_sample.py  ──► data/paysim_5k.csv (gitignored) + data/sampling_metadata.json
                                     │
train_model.py            ──► fraud_pipeline.py (shared feature engineering & validation)
                                     │
                                     ├──► models/fraud_bundle.joblib (~2 MB)
                                     └──► reports/metrics.json + 4 PNG plots
                                     │
app.py (Flask + API)      ──► Dashboard · /predict · /batch · /models · /history · /api/*
app_tkinter.py (Desktop)  ──► Shares fraud_pipeline.py
tests/test_app.py         ──► Automated pytest suite
```

---

## Dataset & Sampling Methodology

- **Source:** PaySim1 (`PS_20174392719_1491204439457_log.csv`)
- **Full Dataset:** 6,362,620 transactions · 8,213 fraud (0.1291%) · 6,354,407 legitimate
- **Sampled Dataset:** **5,000 rows** · 250 fraud (5.00%) · 4,750 legitimate (`seed=42`, stratified by `type`)
- **Why 5% instead of 0.129%?** At 0.129%, a 5,000-row sample would contain only **~6 fraud rows**, leaving ~1 fraud row per validation/test split — statistically unusable for PR-AUC, Recall, F1, or calibration. We preserve exact original labels (never synthetic), stratify by `type`, and document the true population ratio in `data/sampling_metadata.json`.
- **Excluded Features:** `isFlaggedFraud` (naive rule mirroring), `nameOrig` & `nameDest` (high-cardinality synthetic account IDs).

| Type | Full Legit | Full Fraud | Sampled Total | Sampled Fraud |
|---|---:|---:|---:|---:|
| `CASH_IN` | 1,399,284 | 0 | 1,046 | 0 |
| `CASH_OUT` | 2,233,384 | 4,116 | 1,795 | 125 |
| `DEBIT` | 41,432 | 0 | 31 | 0 |
| `PAYMENT` | 2,151,495 | 0 | 1,608 | 0 |
| `TRANSFER` | 528,812 | 4,097 | 520 | 125 |

---

## Model Evaluation (Held-Out Test Set: 750 rows)

Stratified **70% train (3,500) / 15% val (750) / 15% test (750)** split with `seed=42`. The test set was kept completely untouched during model selection, calibration, and threshold tuning.

| Model | 5-Fold CV PR-AUC | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Calibrated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression (Baseline) | 0.9829 ± 0.0191 | 1.0000 | 0.8378 | 0.9118 | 0.9977 | 0.9730 | 0.0000 | 0.00960 | Yes |
| **Random Forest (Selected)** | **1.0000 ± 0.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **0.00009** | Yes |
| XGBoost | 0.9997 ± 0.0006 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.00000 | No |
| Isolation Forest (Unsupervised, p95) | — | 0.5625 | 0.4865 | 0.5217 | 0.8867 | 0.5417 | 0.0196 | 0.05566 | N/A |

*Exact Brier scores and plots are saved in [`reports/metrics.json`](reports/metrics.json).*

> **Ensemble Decision:** The soft-voting ensemble (RF + XGB) did **not** improve over Random Forest on validation PR-AUC, so the simpler calibrated Random Forest model (`threshold=0.8181`) was selected.
>
> **Why are tree scores 1.0000 on PaySim?** PaySim's simulator exhibits well-known artifacts in `oldbalanceOrg`/`newbalanceOrig` and `oldbalanceDest`/`newbalanceDest` (e.g., emptied sender balances and balance discrepancies on fraud). **In real-world banking systems, do not expect 1.00 AUC/PR-AUC** — real fraud models must be validated on temporally split, pre-settlement real logs.

### Evaluation Charts

| Model Comparison | ROC & PR Curves |
|---|---|
| ![Model Comparison](reports/model_comparison.png) | ![ROC & PR Curves](reports/roc_pr_curves.png) |

| Confusion Matrices | Feature Importances |
|---|---|
| ![Confusion Matrices](reports/confusion_matrices.png) | ![Feature Importances](reports/feature_importance.png) |

---

## Leakage Ablation & Experimental External Benchmark (`evaluate_benchmarks.py`)

To demonstrate ML rigor beyond headline scores, two additional controlled benchmarks are evaluated on stratified **70/15/15 (`seed=42`)** splits:

![Benchmark Comparison](reports/benchmark_comparison.png)

### Benchmark B — PaySim 5K Pre-Settlement Ablation
Drops post-settlement balances (`newbalanceOrig`, `newbalanceDest`) and all derived error/diff features (`orig_balance_diff`, `dest_balance_diff`, `orig_error`, `dest_error`, `orig_emptied`, `dest_is_zero_after`).

| Model | 5-Fold CV PR-AUC | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6997 ± 0.0347 | 0.7083 | 0.4595 | 0.5574 | 0.9530 | 0.6451 | 0.0098 |
| Random Forest | 0.9993 ± 0.0013 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| XGBoost | 0.9979 ± 0.0025 | 0.9730 | 0.9730 | 0.9730 | 1.0000 | 0.9993 | 0.0014 |

*Takeaway:* Removing post-settlement features drops Logistic Regression PR-AUC from **0.9730 → 0.6451** and XGBoost F1 from **1.0000 → 0.9730**, proving how strongly PaySim's balance mechanics drive performance. Tree models still score high because `amount_to_orig_balance` captures PaySim's simulated full-balance drain pattern.

### Benchmark C — Third-Party 2,666-row CSV (Experimental Only)
Source: `https://github.com/anuragaryanyt/upiFraudDetection` (raw CSV gitignored). **Caveats:** forensic audit indicates this is **not** genuine Indian UPI data — it contains 5-digit US ZIP codes (`1330`–`99783`), 49 encoded US states (`0`–`50`), 9 hardcoded sequential fake `upi_number` prefixes, missing days `5–12`, constant `trans_year=2022`, **no license**, and an inverted **59.19% fraud rate** (1,578 fraud / 1,088 legitimate). Dropped `Unnamed: 0`, `trans_year`, `upi_number`, and `zip`.

| Model | 5-Fold CV PR-AUC | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9364 ± 0.0147 | 0.7214 | 0.9831 | 0.8321 | 0.9188 | 0.9480 | 0.5521 |
| Random Forest | 0.9906 ± 0.0033 | 0.9786 | 0.9662 | 0.9724 | 0.9936 | 0.9959 | 0.0307 |
| XGBoost | 0.9949 ± 0.0018 | 0.9474 | 0.9873 | 0.9669 | 0.9962 | 0.9976 | 0.0798 |

---

## Setup & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create the reproducible 5,000-row PaySim sample (streams without saving 493 MB)
python prepare_paysim_sample.py

# 3. Train, evaluate, calibrate, and export model bundle + charts
python train_model.py

# 4. Run tests
pytest -v

# 5. Start the web app (http://127.0.0.1:5000)
python app.py
```

### REST API Example

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "step": 398,
    "type": "CASH_OUT",
    "amount": 420000,
    "oldbalanceOrg": 420000,
    "newbalanceOrig": 0,
    "oldbalanceDest": 15000,
    "newbalanceDest": 435000
  }'
```

---

## Known Limitations

- PaySim is **simulated** data; metrics do not represent live bank performance.
- Session transaction history and batch downloads are stored in bounded in-memory queues (resets on restart) — production deployments should use PostgreSQL/Redis and persistent object storage.
- Local model artifacts use `joblib`/pickle — only load trusted artifacts produced by `train_model.py`.
