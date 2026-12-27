"""
Comprehensive PaySim 5K feature ablation study (Phase 1).

Evaluates Logistic Regression, Random Forest, and XGBoost across 5 controlled
feature sets on the exact same stratified 70/15/15 split (seed=42):
  1. full                 — All raw + derived features
  2. no_newbalance_orig   — Drops newbalanceOrig & orig-derived diffs/errors
  3. no_newbalance_dest   — Drops newbalanceDest & dest-derived diffs/errors
  4. pre_settlement_only  — Drops both ending balances & all derived errors/diffs
  5. minimal_no_balances  — Drops ALL balance features (type, step, hour, amount only)

Saves:
  - reports/ablation_results.json
  - reports/ablation_comparison.png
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

ABLATION_CONFIGS: List[Dict[str, Any]] = [
    {
        "id": "full",
        "label": "Full Feature Set",
        "description": "All raw PaySim fields plus balance-derived features.",
        "cat": ["type"],
        "num": [
            "step", "hour_of_day", "amount", "log_amount",
            "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
            "orig_balance_diff", "dest_balance_diff", "orig_error", "dest_error",
            "amount_to_orig_balance", "orig_emptied", "dest_is_zero_before", "dest_is_zero_after",
        ],
    },
    {
        "id": "no_newbalance_orig",
        "label": "No Sender Ending Balance",
        "description": "Drops newbalanceOrig, orig_balance_diff, orig_error, and orig_emptied.",
        "cat": ["type"],
        "num": [
            "step", "hour_of_day", "amount", "log_amount",
            "oldbalanceOrg", "oldbalanceDest", "newbalanceDest",
            "dest_balance_diff", "dest_error", "amount_to_orig_balance",
            "dest_is_zero_before", "dest_is_zero_after",
        ],
    },
    {
        "id": "no_newbalance_dest",
        "label": "No Receiver Ending Balance",
        "description": "Drops newbalanceDest, dest_balance_diff, dest_error, and dest_is_zero_after.",
        "cat": ["type"],
        "num": [
            "step", "hour_of_day", "amount", "log_amount",
            "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
            "orig_balance_diff", "orig_error", "amount_to_orig_balance",
            "orig_emptied", "dest_is_zero_before",
        ],
    },
    {
        "id": "pre_settlement_only",
        "label": "Pre-Settlement Only",
        "description": "Drops both newbalanceOrig and newbalanceDest and all derived diff/error features.",
        "cat": ["type"],
        "num": [
            "step", "hour_of_day", "amount", "log_amount",
            "oldbalanceOrg", "oldbalanceDest",
            "amount_to_orig_balance", "dest_is_zero_before",
        ],
    },
    {
        "id": "minimal_no_balances",
        "label": "No Balance Features",
        "description": "Type, simulation time, and transaction amount only (zero balance leakage).",
        "cat": ["type"],
        "num": ["step", "hour_of_day", "amount", "log_amount"],
    },
]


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


def _plot_ablation(experiments: List[Dict[str, Any]], output_path: Path) -> None:
    sns.set_theme(style="darkgrid")
    labels = [e["label"] for e in experiments]
    model_names = ["Logistic Regression", "Random Forest", "XGBoost"]
    colors = {"Logistic Regression": "#38bdf8", "Random Forest": "#10b981", "XGBoost": "#f59e0b"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(labels))
    width = 0.25

    for ax, metric_key, title in [
        (axes[0], "pr_auc", "Test PR-AUC Across Feature Ablations"),
        (axes[1], "f1", "Test F1-Score Across Feature Ablations"),
    ]:
        for idx, m in enumerate(model_names):
            vals = [e["models"][m]["test_metrics"][metric_key] for e in experiments]
            ax.bar(x + (idx - 1) * width, vals, width, label=m, color=colors[m])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.09)
        ax.set_ylabel("Score")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower left")

    fig.suptitle(
        "PaySim 5K Feature Ablation Study — Isolating Simulator Balance Artifacts",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_ablation() -> Dict[str, Any]:
    df = pd.read_csv(DEFAULT_DATA_PATH)
    y = df["isFraud"].astype(int).to_numpy()
    X_all = engineer_features(df)

    idx = np.arange(len(df))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.30, random_state=SEED, stratify=y
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )
    scale_pos_weight = int((y_train == 0).sum()) / max(int((y_train == 1).sum()), 1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    experiments: List[Dict[str, Any]] = []
    for cfg in ABLATION_CONFIGS:
        cols = cfg["cat"] + cfg["num"]
        prep = ColumnTransformer(
            [
                ("num", StandardScaler(), cfg["num"]),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cfg["cat"]),
            ]
        )
        X_tr = prep.fit_transform(X_all.iloc[idx_train][cols])
        X_va = prep.transform(X_all.iloc[idx_val][cols])
        X_te = prep.transform(X_all.iloc[idx_test][cols])

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=SEED
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=250,
                max_depth=14,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=220,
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

        print(f"\n=== Ablation: {cfg['label']} ({len(cols)} raw/derived cols) ===")
        m_out: Dict[str, Any] = {}
        for mname, est in models.items():
            cv_ap = cross_val_score(est, X_tr, y_train, cv=skf, scoring="average_precision")
            est.fit(X_tr, y_train)
            val_p = est.predict_proba(X_va)[:, 1]
            test_p = est.predict_proba(X_te)[:, 1]
            thr = _best_threshold(y_val, val_p)
            tm = _metrics(y_test, test_p, thr)
            m_out[mname] = {
                "cv_pr_auc_mean": round(float(cv_ap.mean()), 4),
                "cv_pr_auc_std": round(float(cv_ap.std()), 4),
                "test_metrics": tm,
            }
            print(
                f"  {mname:20s} | CV PR-AUC={cv_ap.mean():.4f} | "
                f"Test PR-AUC={tm['pr_auc']:.4f} | ROC-AUC={tm['roc_auc']:.4f} | "
                f"F1={tm['f1']:.4f} | FPR={tm['fpr']:.4f}"
            )

        experiments.append(
            {
                "id": cfg["id"],
                "label": cfg["label"],
                "description": cfg["description"],
                "feature_count": len(cols),
                "features": cols,
                "models": m_out,
            }
        )

    chart_path = REPORTS_DIR / "ablation_comparison.png"
    _plot_ablation(experiments, chart_path)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "dataset": "PaySim 5K (simulated mobile-money transactions)",
        "split_sizes": {
            "train": int(len(idx_train)),
            "val": int(len(idx_val)),
            "test": int(len(idx_test)),
        },
        "experiments": experiments,
    }
    out_json = REPORTS_DIR / "ablation_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}")
    print(f"Saved {chart_path}")
    return report


if __name__ == "__main__":
    run_ablation()
