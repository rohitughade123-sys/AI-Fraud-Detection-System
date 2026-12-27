# FraudGuard AI — Fraud Intelligence & Investigation Platform (v2.1)

A polished, locally runnable **Fraud Intelligence & Investigation Platform** upgraded from an earlier Flask prototype into a complete ML evaluation, simulated live transaction monitoring, SHAP explainability, and SQLite case-management system.

> **Honest Data Disclosure:** This project uses a reproducible **5,000-row stratified sample of PaySim** (`data/paysim_5k.csv`, `seed=42`, 5.00% enriched fraud share vs 0.1291% population prevalence) — *simulated* mobile-money data based on aggregated financial log patterns ([Kaggle: `ealaxi/paysim1`](https://www.kaggle.com/datasets/ealaxi/paysim1) · [arXiv:1709.08945](https://arxiv.org/abs/1709.08945)). It is **not** connected to any live banking network and does **not** use actual individual bank records.

---

## Application Screenshots

*All screenshots below are genuine captures from the live running Flask application.*

### Overview Dashboard
![Overview Dashboard](docs/screenshots/overview.png)

### Live Transaction Monitoring (Incremental Replay)
![Live Monitoring](docs/screenshots/live-monitoring.png)

### Fraud Alert Queue & Investigation Detail (with SHAP)
| Alert Queue | Transaction Investigation & SHAP |
|---|---|
| ![Fraud Alerts](docs/screenshots/fraud-alerts.png) | ![Investigation Detail](docs/screenshots/investigation-detail.png) |

### Case Management, Model Intelligence & Dataset Lab
| Case Management (SQLite) | Dataset Lab |
|---|---|
| ![Case Management](docs/screenshots/case-management.png) | ![Dataset Lab](docs/screenshots/dataset-lab.png) |

### Model Intelligence & Ablation Dashboard
![Model Intelligence](docs/screenshots/model-intelligence.png)

---

## Key Features

- **Live Transaction Replay Engine (`replay_engine.py`)** — Background worker incrementally reads `data/paysim_5k.csv` (strict 10,000-row platform limit), supporting Start, Pause, Resume, Stop, Restart, and speeds (`5 / 10 / 50 / 100 / 250 tx/s`). Strictly strips `isFraud` before inference and tracks ground-truth evaluation separately.
- **Fraud Investigation Console & SQLite Case Management (`investigation_store.py`)** — Persistent WAL-mode SQLite store for cases (`open`, `reviewing`, `confirmed_fraud`, `false_positive`), analyst notes, and immutable audit timelines.
- **Explainable AI (SHAP)** — Every single transaction and investigation page computes genuine per-transaction SHAP contributions showing factors pushing fraud risk **up** or **down**.
- **Dataset Lab (Chunked Streaming CSV)** — Streams uploaded PaySim-compatible CSVs to disk and processes them in configurable chunks (`max 10,000 rows / 10 MB`), enforcing strict schema validation and formula-injection-safe CSV export.
- **Model Intelligence & Data Drift Monitor** — Compares Logistic Regression, Random Forest, XGBoost, and Isolation Forest; includes a **5-set feature ablation study**, **external benchmark caveats**, and feature-distribution drift comparison (explicitly distinguished from concept drift).
- **JSON REST API** — Endpoints for health checks, model info, single predictions, replay controls, and investigation cases.
- **Hardened Security** — `FLASK_DEBUG=false` by default, strict server-side input validation, escaped Jinja templates, security headers (`nosniff`, `DENY`, `same-origin`), allowlisted chart serving, bounded in-memory buffers, and SQL-injection-free parameterized queries.
- **Legacy Tkinter Compatibility** — Updated `app_tkinter.py` to reuse the shared `fraud_pipeline.py` module.

---

## Architecture

```text
prepare_paysim_sample.py  ──► data/paysim_5k.csv (gitignored, 5,000 rows) + sampling_metadata.json
                                     │
train_model.py            ──► fraud_pipeline.py (shared validation, features, SHAP)
evaluate_ablation.py      ──► reports/ablation_results.json + ablation_comparison.png
evaluate_benchmarks.py    ──► reports/benchmarks.json + benchmark_comparison.png
                                     │
models/fraud_bundle.joblib (1.99 MB) ┼──► app.py (Flask Web UI + REST API)
                                     ├──► replay_engine.py (incremental background worker)
                                     ├──► investigation_store.py (SQLite case persistence)
                                     └──► app_tkinter.py (legacy desktop GUI)
```

---

## Tech Stack

- **Backend:** Python 3.10+, Flask 2.2, SQLite (WAL mode), Threading
- **ML & Explainability:** scikit-learn 1.7, XGBoost 3.2, SHAP, pandas, NumPy, joblib
- **Visualization:** Chart.js 4, matplotlib, seaborn
- **Testing:** pytest (20 automated tests)

---

## Model Evaluation (PaySim 5K — Held-Out Test Set: 750 rows)

Stratified **70% train (3,500) / 15% val (750) / 15% test (750)** split (`seed=42`). Test set remained strictly untouched during model selection, calibration, and threshold tuning.

| Model | 5-Fold CV PR-AUC | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Brier | Calibrated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression (Baseline) | 0.9829 ± 0.0191 | 1.0000 | 0.8378 | 0.9118 | 0.9977 | 0.9730 | 0.0000 | 0.00960 | Yes |
| **Random Forest (Selected)** | **1.0000 ± 0.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **0.00009** | Yes |
| XGBoost | 0.9997 ± 0.0006 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.00000 | No |
| Isolation Forest (p95, legit train only) | — | 0.5625 | 0.4865 | 0.5217 | 0.8867 | 0.5417 | 0.0196 | 0.05566 | N/A |

### 5-Set Feature Ablation Study (`evaluate_ablation.py`)

Demonstrates why PaySim headline metrics should **not** be mistaken for real-world bank accuracy:

| Feature Set | Cols | LR PR-AUC | LR F1 | RF PR-AUC | RF F1 | XGB PR-AUC | XGB F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Feature Set | 17 | 0.9756 | 0.9118 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| No Sender Ending Balance | 13 | 0.7983 | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 0.9863 |
| No Receiver Ending Balance | 13 | 0.9694 | 0.8986 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Pre-Settlement Only (no `newbalance*`) | 9 | 0.6451 | 0.5574 | 1.0000 | 1.0000 | 0.9993 | 0.9863 |
| **No Balance Features** | **5** | **0.5111** | **0.4595** | **0.7288** | **0.6667** | **0.7313** | **0.6389** |

![Feature Ablation Comparison](reports/ablation_comparison.png)

> **Experimental External Benchmark Note:** An audited third-party 2,666-row GitHub CSV (`anuragaryanyt/upiFraudDetection`, gitignored) was evaluated *strictly as an experimental comparison* in `reports/benchmarks.json`. Forensic checks showed 5-digit US ZIP codes, 49 encoded US states, fake sequential `upi_number` prefixes, missing days 5–12, no license, and an inverted 59.19% fraud rate — it is **not** presented as genuine Indian UPI data.

---

## Local Setup & Run Instructions

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (If needed) Generate the reproducible 5,000-row PaySim sample
python prepare_paysim_sample.py

# 3. (If retraining) Train model bundle + generate evaluation & ablation reports
python train_model.py
python evaluate_ablation.py

# 4. Run automated test suite (20 tests)
python -m pytest -v tests/test_app.py

# 5. Start the platform locally (http://127.0.0.1:5000)
python app.py
```

---

## REST API Summary

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health, model status, replay state, SQLite case count |
| `GET` | `/api/model-info` | Active model metadata, threshold, schema, evaluation report |
| `POST` | `/api/predict` | Score a PaySim JSON transaction with SHAP explanation |
| `GET` | `/api/replay/status` | Current replay state, throughput, alerts, post-prediction eval |
| `POST` | `/api/replay/start` | Start replay (`{"speed": 50}`) |
| `POST` | `/api/replay/pause` / `resume` / `stop` / `restart` | Replay lifecycle controls |
| `POST` | `/api/replay/speed` | Adjust replay speed (`5, 10, 50, 100, 250`) |
| `GET` | `/api/replay/alerts` | Filterable flagged alert queue |
| `GET` / `POST` | `/api/cases` | List or create SQLite investigation cases |

---

## Known Limitations & Future Scope

- **Simulated data only:** PaySim does not reflect real bank fraud prevalence, merchant networks, or card/UPI device telemetry.
- **5% enriched training balance:** Raw model probabilities from the 5K sample are not calibrated to live low-prevalence payment streams (0.05%–0.2%).
- **Local-first design:** Replay feed and session history use bounded in-memory buffers; investigation cases persist in local SQLite (`data/investigations.db`, gitignored).
- **Future Scope:** Real-world anonymized dataset validation (e.g., ULB/Worldline `creditcard.csv`), PostgreSQL/Redis backing store, role-based analyst auth, and scheduled drift alerting.
