"""
Additional ML rigor benchmarks (CPU-only, reproducible, seed=42):

1. Benchmark B — PaySim 5K Pre-Settlement Ablation:
   Drops post-settlement balances (newbalanceOrig, newbalanceDest) and all
   derived features that depend on them, exposing realistic pre-transaction
   fraud performance without PaySim's balance-error simulator artifacts.

2. Benchmark C — Third-Party 2,666-row CSV ("upi_fraud_dataset.csv"):
   EXPERIMENTAL COMPARISON ONLY. Audit established this CSV is unverified,
   unlicensed, and exhibits strong signatures of a US Sparkov credit-card
   subset with sequential fake phone prefixes and 59.19% fraud.
   Evaluates all 2,666 original rows (no synthetic rows, no duplication).

Outputs:
  - reports/benchmarks.json
  - reports/benchmark_comparison.png
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from fraud_pipeline import DEFAULT_DATA_PATH, REPORTS_DIR, engineer_features

SEED = 42
UPI_RAW_PATH = Path(__file__).resolve().parent / "data" / "upi_fraud_dataset_raw.csv"

# Strictly pre-settlement features for PaySim ablation (no newbalance* fields!)
ABLATED_CAT = ["type"]
ABLATED_NUM = [
    "step",
    "hour_of_day",
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "amount_to_orig_balance",
    "dest_is_zero_before",
]

# Third-party CSV features after dropping leaky/invalid/useless columns
UPI_CAT = ["category", "state"]
UPI_NUM = ["trans_hour", "trans_day", "trans_month", "age", "trans_amount"]


def _best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    prec, rec, thrs = precision_recall_curve(y_true, probs)
    if len(thrs) == 0:
        return 0.5
    f1s = (2 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(np.clip(thrs[int(np.argmax(f1s))], 0.05, 0.95))


def _metrics(y_true: np.ndarray, probs: np.ndarray, thr: float) -> Dict[str, Any]:
    preds = (probs >= thr).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "threshold": round(float(thr), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(float(fpr), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _evaluate_suite(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    num_cols: List[str],
    cat_cols: List[str],
    label: str,
) -> Dict[str, Any]:
    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        X_raw, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_train = preprocessor.fit_transform(X_train_df)
    X_val = preprocessor.transform(X_val_df)
    X_test = preprocessor.transform(X_test_df)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    out: Dict[str, Any] = {}
    print(f"\n=== {label} (train={len(y_train)}, val={len(y_val)}, test={len(y_test)}) ===")
    for name, est in models.items():
        cv_ap = cross_val_score(est, X_train, y_train, cv=skf, scoring="average_precision")
        est.fit(X_train, y_train)
        val_p = est.predict_proba(X_val)[:, 1]
        test_p = est.predict_proba(X_test)[:, 1]
        thr = _best_threshold(y_val, val_p)
        tm = _metrics(y_test, test_p, thr)
        out[name] = {
            "cv_pr_auc_mean": round(float(cv_ap.mean()), 4),
            "cv_pr_auc_std": round(float(cv_ap.std()), 4),
            "test_metrics": tm,
        }
        print(
            f"  {name:20s} | CV PR-AUC={cv_ap.mean():.4f}±{cv_ap.std():.4f} | "
            f"Test PR-AUC={tm['pr_auc']:.4f} | ROC-AUC={tm['roc_auc']:.4f} | "
            f"F1={tm['f1']:.4f} | P={tm['precision']:.4f} | R={tm['recall']:.4f} | FPR={tm['fpr']:.4f}"
        )

    return {
        "split_sizes": {
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "models": out,
    }


def _save_comparison_chart(
    full_metrics: Dict[str, Any],
    ablated_metrics: Dict[str, Any],
    upi_metrics: Dict[str, Any],
    output_path: Path,
) -> None:
    sns.set_theme(style="darkgrid")
    model_names = ["Logistic Regression", "Random Forest", "XGBoost"]
    x = np.arange(len(model_names))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric_key, title in [
        (axes[0], "pr_auc", "Test PR-AUC (Average Precision)"),
        (axes[1], "f1", "Test F1-Score"),
    ]:
        v_full = [full_metrics[m]["test_metrics"][metric_key] for m in model_names]
        v_abl = [ablated_metrics[m]["test_metrics"][metric_key] for m in model_names]
        v_upi = [upi_metrics[m]["test_metrics"][metric_key] for m in model_names]

        ax.bar(x - width, v_full, width, label="PaySim 5K (Full)", color="#0ea5e9")
        ax.bar(x, v_abl, width, label="PaySim 5K (Pre-Settlement Ablated)", color="#f59e0b")
        ax.bar(x + width, v_upi, width, label="2.67K Third-Party CSV (Experimental)", color="#a855f7")

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, fontsize=9)
        ax.set_ylim(0, 1.09)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Score")
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        "Leakage Ablation & Experimental External Benchmark Comparison",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    # Load existing full-feature PaySim test metrics for apples-to-apples reference
    full_report_path = REPORTS_DIR / "metrics.json"
    full_report = json.loads(full_report_path.read_text(encoding="utf-8"))

    # --- Benchmark B: PaySim 5K Pre-Settlement Ablation ---
    ps_df = pd.read_csv(DEFAULT_DATA_PATH)
    ps_feat = engineer_features(ps_df)[ABLATED_CAT + ABLATED_NUM]
    ps_y = ps_df["isFraud"].astype(int).to_numpy()
    b_res = _evaluate_suite(
        ps_feat,
        ps_y,
        num_cols=ABLATED_NUM,
        cat_cols=ABLATED_CAT,
        label="Benchmark B: PaySim 5K Pre-Settlement Ablation",
    )

    # --- Benchmark C: Third-Party 2,666-row CSV (Experimental) ---
    if not UPI_RAW_PATH.exists():
        raise FileNotFoundError(
            f"Raw audit file not found at {UPI_RAW_PATH}."
        )
    upi_df = pd.read_csv(UPI_RAW_PATH)
    upi_feat = upi_df[UPI_CAT + UPI_NUM].copy()
    upi_feat["category"] = upi_feat["category"].astype(str)
    upi_feat["state"] = upi_feat["state"].astype(str)
    upi_y = upi_df["fraud_risk"].astype(int).to_numpy()
    c_res = _evaluate_suite(
        upi_feat,
        upi_y,
        num_cols=UPI_NUM,
        cat_cols=UPI_CAT,
        label="Benchmark C: Third-Party 2,666-row CSV (Experimental)",
    )

    chart_path = REPORTS_DIR / "benchmark_comparison.png"
    _save_comparison_chart(
        full_metrics=full_report["models"],
        ablated_metrics=b_res["models"],
        upi_metrics=c_res["models"],
        output_path=chart_path,
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "benchmark_b_paysim_ablated": {
            "title": "PaySim 5K — Pre-Settlement Feature Ablation",
            "purpose": (
                "Measure realistic fraud detection performance after removing "
                "post-settlement balances (newbalanceOrig, newbalanceDest) and all "
                "derived error/diff features that expose PaySim simulator artifacts."
            ),
            "total_rows": int(len(ps_df)),
            "fraud_rows": int(ps_y.sum()),
            "fraud_rate": round(float(ps_y.mean()), 4),
            "features_used": ABLATED_CAT + ABLATED_NUM,
            "features_dropped": [
                "newbalanceOrig",
                "newbalanceDest",
                "orig_balance_diff",
                "dest_balance_diff",
                "orig_error",
                "dest_error",
                "orig_emptied",
                "dest_is_zero_after",
            ],
            **b_res,
        },
        "benchmark_c_third_party_upi": {
            "title": "Third-Party 2,666-row CSV (Experimental — Unverified Origin)",
            "source_url": "https://github.com/anuragaryanyt/upiFraudDetection",
            "sha256": "dd57c8fc43a25a975d5f4340be41edc6bbd0835f6fe97e00dddc599392ab07d0",
            "license": "None specified (all rights reserved by default; raw CSV kept out of Git)",
            "caveats": [
                "Forensic audit shows 5-digit US ZIP codes (1330-99783) and 49 encoded states (0-50), consistent with a US Sparkov credit-card subset disguised as Indian UPI.",
                "Actual class balance is 59.19% fraud (1,578 fraud / 1,088 legitimate) — inverted and unrealistic for payment fraud.",
                "Sequential fake phone prefixes (9 hardcoded 4-digit prefixes) used as upi_number.",
                "Days 5-12 are completely missing; trans_year is constant (2022); category/state legends are missing.",
                "No independent verification of fraud labels exists.",
            ],
            "total_rows": int(len(upi_df)),
            "fraud_rows": int(upi_y.sum()),
            "legitimate_rows": int((upi_y == 0).sum()),
            "fraud_rate": round(float(upi_y.mean()), 4),
            "features_used": UPI_CAT + UPI_NUM,
            "features_dropped": ["Unnamed: 0", "trans_year", "upi_number", "zip"],
            **c_res,
        },
    }

    out_json = REPORTS_DIR / "benchmarks.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")
    print(f"Saved {chart_path}")


if __name__ == "__main__":
    main()
