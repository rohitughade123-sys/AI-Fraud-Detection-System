"""
Shared PaySim preprocessing, feature engineering, validation,
inference, and SHAP explainability pipeline.

Used identically by:
  - train_model.py
  - app.py (Flask web UI, REST API, batch CSV analysis)
  - tests/
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_BUNDLE_PATH = MODELS_DIR / "fraud_bundle.joblib"
DEFAULT_DATA_PATH = BASE_DIR / "data" / "paysim_5k.csv"
REPORTS_DIR = BASE_DIR / "reports"

VALID_TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

RAW_REQUIRED_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

CATEGORICAL_FEATURES = ["type"]

NUMERIC_FEATURES = [
    "step",
    "hour_of_day",
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_diff",
    "dest_balance_diff",
    "orig_error",
    "dest_error",
    "amount_to_orig_balance",
    "orig_emptied",
    "dest_is_zero_before",
    "dest_is_zero_after",
]

FEATURE_LABELS: Dict[str, str] = {
    "type": "Transaction Type",
    "step": "Simulation Hour (step)",
    "hour_of_day": "Hour of Day",
    "amount": "Transaction Amount",
    "log_amount": "Log(1 + Amount)",
    "oldbalanceOrg": "Sender Start Balance",
    "newbalanceOrig": "Sender End Balance",
    "oldbalanceDest": "Receiver Start Balance",
    "newbalanceDest": "Receiver End Balance",
    "orig_balance_diff": "Sender Balance Change",
    "dest_balance_diff": "Receiver Balance Change",
    "orig_error": "Sender Balance Discrepancy",
    "dest_error": "Receiver Balance Discrepancy",
    "amount_to_orig_balance": "Amount / Sender Start Balance",
    "orig_emptied": "Sender Account Emptied",
    "dest_is_zero_before": "Receiver Start Balance Zero",
    "dest_is_zero_after": "Receiver End Balance Zero",
}


class ValidationError(ValueError):
    """Raised when transaction input fails schema or range checks."""


def _parse_finite_float(raw: Any, field: str, min_val: float = 0.0, max_val: float = 1e12) -> float:
    if raw is None or raw == "":
        raise ValidationError(f"Missing required field: {field}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Invalid numeric value for {field}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValidationError(f"Value for {field} must be finite.")
    if val < min_val:
        raise ValidationError(f"Value for {field} must be >= {min_val}.")
    if val > max_val:
        raise ValidationError(f"Value for {field} must be <= {max_val:,.0f}.")
    return val


def validate_transaction_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a single PaySim-compatible transaction record."""
    if not isinstance(payload, dict):
        raise ValidationError("Transaction payload must be a JSON object.")

    tx_type = str(payload.get("type", "")).strip().upper()
    if tx_type not in VALID_TRANSACTION_TYPES:
        raise ValidationError(
            f"Invalid transaction type {tx_type!r}. "
            f"Allowed: {', '.join(VALID_TRANSACTION_TYPES)}."
        )

    step_val = _parse_finite_float(payload.get("step"), "step", min_val=1, max_val=10000)
    if abs(step_val - round(step_val)) > 1e-6:
        raise ValidationError("Field 'step' must be an integer hour (e.g., 1 to 743).")

    amount = _parse_finite_float(payload.get("amount"), "amount", min_val=0.0, max_val=1e11)
    old_org = _parse_finite_float(payload.get("oldbalanceOrg"), "oldbalanceOrg", min_val=0.0, max_val=1e11)
    new_org = _parse_finite_float(payload.get("newbalanceOrig"), "newbalanceOrig", min_val=0.0, max_val=1e11)
    old_dest = _parse_finite_float(payload.get("oldbalanceDest"), "oldbalanceDest", min_val=0.0, max_val=1e11)
    new_dest = _parse_finite_float(payload.get("newbalanceDest"), "newbalanceDest", min_val=0.0, max_val=1e11)

    return {
        "step": int(round(step_val)),
        "type": tx_type,
        "amount": amount,
        "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic model features from raw PaySim columns."""
    out = pd.DataFrame(index=df.index)
    step = pd.to_numeric(df["step"], errors="raise").astype(float)
    amount = pd.to_numeric(df["amount"], errors="raise").astype(float)
    old_org = pd.to_numeric(df["oldbalanceOrg"], errors="raise").astype(float)
    new_org = pd.to_numeric(df["newbalanceOrig"], errors="raise").astype(float)
    old_dest = pd.to_numeric(df["oldbalanceDest"], errors="raise").astype(float)
    new_dest = pd.to_numeric(df["newbalanceDest"], errors="raise").astype(float)

    out["type"] = df["type"].astype(str).str.strip().str.upper()
    out["step"] = step
    out["hour_of_day"] = step % 24.0
    out["amount"] = amount
    out["log_amount"] = np.log1p(np.maximum(amount, 0.0))
    out["oldbalanceOrg"] = old_org
    out["newbalanceOrig"] = new_org
    out["oldbalanceDest"] = old_dest
    out["newbalanceDest"] = new_dest
    out["orig_balance_diff"] = old_org - new_org
    out["dest_balance_diff"] = new_dest - old_dest
    out["orig_error"] = new_org + amount - old_org
    out["dest_error"] = old_dest + amount - new_dest
    out["amount_to_orig_balance"] = amount / (old_org + 1.0)
    out["orig_emptied"] = ((old_org > 0.0) & (new_org == 0.0)).astype(float)
    out["dest_is_zero_before"] = (old_dest == 0.0).astype(float)
    out["dest_is_zero_after"] = (new_dest == 0.0).astype(float)

    return out[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


def classify_risk(probability: float, threshold: float) -> Dict[str, str]:
    """Map calibrated fraud probability to a clear risk tier and action."""
    low_cut = max(0.15, round(threshold * 0.5, 2))
    high_cut = max(threshold, 0.50)

    if probability >= high_cut:
        return {
            "prediction_label": "FRAUD",
            "is_fraud_pred": 1,
            "risk_level": "High Risk",
            "risk_class": "high",
            "recommendation": (
                "Hold or block the transaction and escalate for manual review "
                "or step-up authentication."
            ),
        }
    if probability >= low_cut:
        return {
            "prediction_label": "SUSPICIOUS",
            "is_fraud_pred": 0,
            "risk_level": "Medium Risk",
            "risk_class": "medium",
            "recommendation": (
                "Flag for secondary verification (OTP / analyst queue) before settlement."
            ),
        }
    return {
        "prediction_label": "LEGITIMATE",
        "is_fraud_pred": 0,
        "risk_level": "Low Risk",
        "risk_class": "low",
        "recommendation": "Transaction looks consistent with legitimate activity.",
    }


def _humanize_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output name into a readable label."""
    if raw_name.startswith("categorical__type_"):
        tx_type = raw_name.replace("categorical__type_", "")
        return f"Type = {tx_type}"
    if raw_name.startswith("numeric__"):
        key = raw_name.replace("numeric__", "")
        return FEATURE_LABELS.get(key, key)
    return FEATURE_LABELS.get(raw_name, raw_name)


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection when exporting CSV cells."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


@dataclass
class FraudModelService:
    bundle: Dict[str, Any]
    _shap_explainer: Any = None

    @classmethod
    def load(cls, bundle_path: Path = DEFAULT_BUNDLE_PATH) -> "FraudModelService":
        path = Path(bundle_path).resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {path}. Run train_model.py first."
            )
        bundle = joblib.load(path)
        required_keys = {
            "model_name",
            "model",
            "preprocessor",
            "iso_forest",
            "threshold",
            "feature_names",
            "anomaly_reference",
        }
        missing = required_keys - set(bundle.keys())
        if missing:
            raise ValueError(f"Model bundle missing required keys: {sorted(missing)}")
        return cls(bundle=bundle)

    @property
    def model_name(self) -> str:
        return str(self.bundle["model_name"])

    @property
    def threshold(self) -> float:
        return float(self.bundle["threshold"])

    @property
    def feature_names(self) -> List[str]:
        return list(self.bundle["feature_names"])

    def _get_shap_explainer(self) -> Optional[Any]:
        if self._shap_explainer is not None:
            return self._shap_explainer
        try:
            import shap
        except ImportError:
            return None

        base_est = self.bundle.get("explain_model") or self.bundle["model"]
        background = self.bundle.get("shap_background")
        try:
            self._shap_explainer = shap.TreeExplainer(base_est)
        except Exception:
            if background is not None:
                try:
                    self._shap_explainer = shap.LinearExplainer(base_est, background)
                except Exception:
                    return None
        return self._shap_explainer

    def explain_instance(
        self, X_processed: np.ndarray, top_k: int = 8
    ) -> Dict[str, Any]:
        """Return genuine per-transaction SHAP contributions for one sample."""
        explainer = self._get_shap_explainer()
        if explainer is None:
            return {
                "method": "unavailable",
                "base_value": None,
                "contributions": [],
                "note": "SHAP explainer unavailable in current environment.",
            }

        try:
            raw_vals = explainer.shap_values(X_processed)
            # Handle binary SHAP output shapes across shap versions.
            if isinstance(raw_vals, list):
                vals = np.asarray(raw_vals[1])[0]
                base = explainer.expected_value
                base_value = float(base[1]) if hasattr(base, "__len__") else float(base)
            else:
                arr = np.asarray(raw_vals)
                if arr.ndim == 3:
                    vals = arr[0, :, 1]
                    base = explainer.expected_value
                    base_value = float(base[1]) if hasattr(base, "__len__") else float(base)
                else:
                    vals = arr[0]
                    base = explainer.expected_value
                    base_value = float(np.ravel(base)[0])
        except Exception as exc:
            return {
                "method": "error",
                "base_value": None,
                "contributions": [],
                "note": f"Could not compute SHAP values: {exc}",
            }

        names = self.feature_names
        items = []
        for idx, (fname, contrib) in enumerate(zip(names, vals)):
            c = float(contrib)
            items.append(
                {
                    "feature": fname,
                    "label": _humanize_feature_name(fname),
                    "contribution": round(c, 5),
                    "direction": "increases_risk" if c >= 0 else "decreases_risk",
                    "abs_contribution": abs(c),
                }
            )

        items.sort(key=lambda d: d["abs_contribution"], reverse=True)
        top_items = items[:top_k]
        for item in top_items:
            item.pop("abs_contribution", None)

        return {
            "method": f"SHAP ({self.bundle.get('explain_model_name', self.model_name)})",
            "base_value": round(base_value, 5),
            "contributions": top_items,
            "note": (
                "Positive values push the prediction toward higher fraud risk; "
                "negative values push it toward legitimate."
            ),
        }

    def predict_one(
        self, payload: Dict[str, Any], include_explanation: bool = True
    ) -> Dict[str, Any]:
        """Validate, preprocess, score, and explain a single transaction."""
        cleaned = validate_transaction_dict(payload)
        raw_df = pd.DataFrame([cleaned])
        feat_df = engineer_features(raw_df)
        X_proc = self.bundle["preprocessor"].transform(feat_df)

        prob = float(self.bundle["model"].predict_proba(X_proc)[0, 1])
        anomaly_raw = float(-self.bundle["iso_forest"].decision_function(X_proc)[0])
        ref = np.asarray(self.bundle["anomaly_reference"], dtype=float)
        anomaly_pct = float(np.mean(ref <= anomaly_raw) * 100.0) if len(ref) else 0.0

        risk = classify_risk(prob, self.threshold)

        result: Dict[str, Any] = {
            "input": cleaned,
            "model_name": self.model_name,
            "threshold": round(self.threshold, 4),
            "fraud_probability": round(prob, 6),
            "fraud_probability_pct": round(prob * 100.0, 2),
            "anomaly_score": round(anomaly_raw, 5),
            "anomaly_percentile": round(anomaly_pct, 1),
            "anomaly_flag": bool(anomaly_pct >= 95.0),
            **risk,
        }
        if include_explanation:
            result["explanation"] = self.explain_instance(X_proc)
        return result

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a validated batch DataFrame efficiently in one pass."""
        feat_df = engineer_features(df)
        X_proc = self.bundle["preprocessor"].transform(feat_df)
        probs = self.bundle["model"].predict_proba(X_proc)[:, 1]
        anom_raw = -self.bundle["iso_forest"].decision_function(X_proc)
        ref = np.asarray(self.bundle["anomaly_reference"], dtype=float)
        anom_pct = np.array([np.mean(ref <= a) * 100.0 for a in anom_raw]) if len(ref) else np.zeros_like(anom_raw)

        labels = []
        risk_levels = []
        is_pred = []
        for p in probs:
            r = classify_risk(float(p), self.threshold)
            labels.append(r["prediction_label"])
            risk_levels.append(r["risk_level"])
            is_pred.append(r["is_fraud_pred"])

        out = df.copy()
        out["fraud_probability"] = np.round(probs, 6)
        out["fraud_probability_pct"] = np.round(probs * 100.0, 2)
        out["prediction_label"] = labels
        out["risk_level"] = risk_levels
        out["is_fraud_pred"] = is_pred
        out["anomaly_score"] = np.round(anom_raw, 5)
        out["anomaly_percentile"] = np.round(anom_pct, 1)
        return out
