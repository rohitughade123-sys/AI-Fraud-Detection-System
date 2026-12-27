"""
Reproducible ML training & evaluation pipeline on the 5,000-row PaySim sample.

Evaluates:
  - Logistic Regression (baseline)
  - Random Forest
  - XGBoost
  - Isolation Forest (unsupervised anomaly detector fit on legitimate train rows)
  - Soft-Voting Ensemble (kept ONLY if validation PR-AUC improves over best single model)

Splits:
  - Stratified 70% train / 15% validation / 15% test (seed=42)
  - Test set is strictly untouched during model selection, calibration check, and threshold tuning.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, VotingClassifier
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
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from fraud_pipeline import (
    BASE_DIR,
    CATEGORICAL_FEATURES,
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    REPORTS_DIR,
    engineer_features,
)

SEED = 42


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Tune classification threshold on validation set to maximize F1-score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5
    f1s = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))


def compute_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(float(fpr), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 5),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def save_plots(
    results: Dict[str, Dict[str, Any]],
    test_probs: Dict[str, np.ndarray],
    y_test: np.ndarray,
    feature_names: List[str],
    explain_model: Any,
    reports_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="darkgrid")

    # 1. Model comparison bar chart
    names = list(results.keys())
    metrics_to_plot = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    x = np.arange(len(names))
    width = 0.15

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, m in enumerate(metrics_to_plot):
        vals = [results[n]["test_metrics"][m] for n in names]
        ax.bar(x + i * width, vals, width, label=m.upper().replace("_", "-"))
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(names, rotation=12)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("PaySim 5K — Held-Out Test Set Model Comparison")
    ax.legend(loc="lower right", ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(reports_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. ROC & PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_a = results[name]["test_metrics"]["roc_auc"]
        ax1.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_a:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_a = results[name]["test_metrics"]["pr_auc"]
        ax2.plot(rec, prec, lw=2, label=f"{name} (AP={pr_a:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curves (Test Set)")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curves (Test Set)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(reports_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 3. Confusion matrices grid
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 3.6))
    if n_models == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        cm_d = results[name]["test_metrics"]["confusion_matrix"]
        mat = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"],
            ax=ax,
        )
        ax.set_title(f"{name}\n(thr={results[name]['test_metrics']['threshold']:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 4. Feature importance of explainable winning model
    if hasattr(explain_model, "feature_importances_"):
        importances = np.asarray(explain_model.feature_importances_)
        order = np.argsort(importances)[-12:]
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.barh(
            [feature_names[i].replace("numeric__", "").replace("categorical__", "") for i in order],
            importances[order],
            color="#0ea5e9",
        )
        ax.set_title("Top Feature Importances (Tree-Based Model)")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(reports_dir / "feature_importance.png", dpi=150)
        plt.close(fig)


def train_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Any]:
    if not data_path.exists():
        raise FileNotFoundError(
            f"PaySim sample not found at {data_path}. Run prepare_paysim_sample.py first."
        )

    df = pd.read_csv(data_path)
    if "isFraud" not in df.columns:
        raise ValueError("Dataset must contain 'isFraud' column.")

    y = df["isFraud"].astype(int).to_numpy()
    X_raw = engineer_features(df)

    # Stratified 70 / 15 / 15 split
    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        X_raw, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_df)
    X_val = preprocessor.transform(X_val_df)
    X_test = preprocessor.transform(X_test_df)
    feature_names = list(preprocessor.get_feature_names_out())

    # Compute imbalance weight strictly from training set
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    print(
        f"Data splits: train={len(y_train)} (fraud={n_pos}), "
        f"val={len(y_val)} (fraud={int(y_val.sum())}), "
        f"test={len(y_test)} (fraud={int(y_test.sum())})"
    )

    # 1. Isolation Forest (unsupervised anomaly detector fit on legitimate train rows only)
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=SEED,
        n_jobs=-1,
    )
    iso.fit(X_train[y_train == 0])
    iso_val_scores = -iso.decision_function(X_val)
    iso_test_scores = -iso.decision_function(X_test)
    iso_ref_scores = -iso.decision_function(X_train)
    # Normalize anomaly score to [0, 1] for ROC/PR evaluation only
    iso_test_norm = (iso_test_scores - iso_val_scores.min()) / max(
        iso_val_scores.max() - iso_val_scores.min(), 1e-9
    )
    iso_test_norm = np.clip(iso_test_norm, 0.0, 1.0)
    iso_threshold = float(np.percentile(iso_val_scores, 95))
    iso_val_metrics = {
        "roc_auc": round(float(roc_auc_score(y_val, iso_val_scores)), 4),
        "pr_auc": round(float(average_precision_score(y_val, iso_val_scores)), 4),
    }
    iso_test_metrics = compute_metrics(
        y_test,
        np.clip(
            (iso_test_scores - iso_val_scores.min())
            / max(iso_val_scores.max() - iso_val_scores.min(), 1e-9),
            0.0,
            1.0,
        ),
        threshold=float(
            np.clip(
                (iso_threshold - iso_val_scores.min())
                / max(iso_val_scores.max() - iso_val_scores.min(), 1e-9),
                0.0,
                1.0,
            )
        ),
    )

    # 2. Candidate supervised classifiers
    candidates: Dict[str, Any] = {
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
    results: Dict[str, Dict[str, Any]] = {}
    val_probs: Dict[str, np.ndarray] = {}
    test_probs: Dict[str, np.ndarray] = {}
    fitted_raw: Dict[str, Any] = {}
    fitted_selected: Dict[str, Any] = {}

    for name, est in candidates.items():
        cv_ap = cross_val_score(est, X_train, y_train, cv=skf, scoring="average_precision")
        est.fit(X_train, y_train)
        fitted_raw[name] = est

        # Check whether Platt sigmoid calibration improves validation Brier score
        raw_val_p = est.predict_proba(X_val)[:, 1]
        raw_brier = brier_score_loss(y_val, raw_val_p)

        cal = CalibratedClassifierCV(est, method="sigmoid", cv=5)
        cal.fit(X_train, y_train)
        cal_val_p = cal.predict_proba(X_val)[:, 1]
        cal_brier = brier_score_loss(y_val, cal_val_p)

        use_calibrated = cal_brier < raw_brier
        chosen_est = cal if use_calibrated else est
        chosen_val_p = cal_val_p if use_calibrated else raw_val_p
        chosen_test_p = chosen_est.predict_proba(X_test)[:, 1]

        thr = find_best_threshold(y_val, chosen_val_p)
        val_m = compute_metrics(y_val, chosen_val_p, thr)
        test_m = compute_metrics(y_test, chosen_test_p, thr)

        fitted_selected[name] = chosen_est
        val_probs[name] = chosen_val_p
        test_probs[name] = chosen_test_p
        results[name] = {
            "cv_pr_auc_mean": round(float(cv_ap.mean()), 4),
            "cv_pr_auc_std": round(float(cv_ap.std()), 4),
            "calibrated": bool(use_calibrated),
            "val_brier_raw": round(float(raw_brier), 5),
            "val_brier_calibrated": round(float(cal_brier), 5),
            "val_metrics": val_m,
            "test_metrics": test_m,
        }
        print(
            f"  {name:20s} | CV PR-AUC={cv_ap.mean():.4f}±{cv_ap.std():.4f} | "
            f"Test PR-AUC={test_m['pr_auc']:.4f} | ROC-AUC={test_m['roc_auc']:.4f} | "
            f"F1={test_m['f1']:.4f} | P={test_m['precision']:.4f} | R={test_m['recall']:.4f} | "
            f"cal={use_calibrated}"
        )

    # Best single model by validation PR-AUC (tie-break by validation F1)
    best_single_name = max(
        results.keys(),
        key=lambda n: (results[n]["val_metrics"]["pr_auc"], results[n]["val_metrics"]["f1"]),
    )
    best_single_val_ap = results[best_single_name]["val_metrics"]["pr_auc"]

    # 3. Evaluate Soft-Voting Ensemble (RF + XGB) ONLY if it beats best single model on val PR-AUC
    ens_val_p = 0.5 * val_probs["Random Forest"] + 0.5 * val_probs["XGBoost"]
    ens_thr = find_best_threshold(y_val, ens_val_p)
    ens_val_m = compute_metrics(y_val, ens_val_p, ens_thr)
    ensemble_kept = ens_val_m["pr_auc"] > best_single_val_ap

    if ensemble_kept:
        ens_est = VotingClassifier(
            estimators=[
                ("rf", fitted_selected["Random Forest"]),
                ("xgb", fitted_selected["XGBoost"]),
            ],
            voting="soft",
            weights=[0.5, 0.5],
        )
        ens_est.fit(X_train, y_train)
        ens_test_p = ens_est.predict_proba(X_test)[:, 1]
        ens_test_m = compute_metrics(y_test, ens_test_p, ens_thr)
        results["Ensemble (RF+XGB)"] = {
            "cv_pr_auc_mean": None,
            "cv_pr_auc_std": None,
            "calibrated": True,
            "val_metrics": ens_val_m,
            "test_metrics": ens_test_m,
        }
        test_probs["Ensemble (RF+XGB)"] = ens_test_p
        selected_name = "Ensemble (RF+XGB)"
        selected_model = ens_est
        selected_thr = ens_thr
        explain_model = fitted_raw["XGBoost"]
        explain_model_name = "XGBoost"
    else:
        selected_name = best_single_name
        selected_model = fitted_selected[best_single_name]
        selected_thr = results[best_single_name]["val_metrics"]["threshold"]
        if best_single_name in ("XGBoost", "Random Forest"):
            explain_model = fitted_raw[best_single_name]
            explain_model_name = best_single_name
        else:
            explain_model = fitted_raw["XGBoost"]
            explain_model_name = "XGBoost"

    # Save compact SHAP background (100 rows from X_train)
    rng = np.random.default_rng(SEED)
    bg_idx = rng.choice(len(X_train), size=min(100, len(X_train)), replace=False)
    shap_background = X_train[bg_idx]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version": "2.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": selected_name,
        "model": selected_model,
        "explain_model": explain_model,
        "explain_model_name": explain_model_name,
        "preprocessor": preprocessor,
        "iso_forest": iso,
        "anomaly_reference": np.sort(iso_ref_scores),
        "threshold": float(selected_thr),
        "feature_names": feature_names,
        "shap_background": shap_background,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
    }
    joblib.dump(bundle, bundle_path, compress=3)

    save_plots(results, test_probs, y_test, feature_names, explain_model, reports_dir)

    # Save summary report JSON
    report = {
        "version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "PaySim1 (simulated mobile-money transactions)",
            "sample_path": str(data_path.relative_to(BASE_DIR))
            if data_path.is_relative_to(BASE_DIR)
            else str(data_path),
            "total_rows": int(len(df)),
            "fraud_rows": int(y.sum()),
            "legitimate_rows": int((y == 0).sum()),
            "fraud_rate": round(float(y.mean()), 6),
            "split_sizes": {
                "train": int(len(y_train)),
                "val": int(len(y_val)),
                "test": int(len(y_test)),
            },
            "excluded_features": {
                "isFlaggedFraud": "Excluded to avoid mirroring a naive hardcoded rule.",
                "nameOrig": "High-cardinality synthetic account identifier.",
                "nameDest": "High-cardinality synthetic account identifier.",
            },
            "type_distribution": {
                k: {
                    "total": int(len(g)),
                    "fraud": int(g["isFraud"].sum()),
                    "legit": int((g["isFraud"] == 0).sum()),
                }
                for k, g in df.groupby("type")
            },
        },
        "selected_model": selected_name,
        "selected_threshold": round(float(selected_thr), 4),
        "ensemble_kept": bool(ensemble_kept),
        "ensemble_rationale": (
            "Ensemble beat the best single model on validation PR-AUC and was selected."
            if ensemble_kept
            else (
                f"Ensemble val PR-AUC ({ens_val_m['pr_auc']:.4f}) did not beat "
                f"{best_single_name} ({best_single_val_ap:.4f}); kept single best model."
            )
        ),
        "models": results,
        "isolation_forest": {
            "fit_on": "legitimate training rows only",
            "val_metrics": iso_val_metrics,
            "test_metrics": iso_test_metrics,
            "p95_anomaly_threshold": round(iso_threshold, 5),
        },
        "bundle_path": str(bundle_path.relative_to(BASE_DIR))
        if bundle_path.is_relative_to(BASE_DIR)
        else str(bundle_path),
        "bundle_size_kb": round(bundle_path.stat().st_size / 1024.0, 1),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"\nSelected model: {selected_name} (threshold={selected_thr:.4f})")
    print(f"Saved bundle: {bundle_path} ({report['bundle_size_kb']} KB)")
    print(f"Saved report: {reports_dir / 'metrics.json'}")
    return report


if __name__ == "__main__":
    train_pipeline()
