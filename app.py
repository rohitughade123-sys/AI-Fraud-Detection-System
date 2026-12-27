"""
AI Fraud Detection System — Flask Web Application & REST API (v2.0)

Powered by a reproducible PaySim 5K pipeline with Logistic Regression,
Random Forest, XGBoost, Isolation Forest anomaly detection, and SHAP explainability.
"""

from __future__ import annotations

import io
import json
import os
import secrets
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import pandas as pd
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from fraud_pipeline import (
    BASE_DIR,
    DEFAULT_BUNDLE_PATH,
    RAW_REQUIRED_COLUMNS,
    REPORTS_DIR,
    VALID_TRANSACTION_TYPES,
    FraudModelService,
    ValidationError,
    sanitize_csv_cell,
    validate_transaction_dict,
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_BATCH_ROWS = 10_000
ALLOWED_REPORT_IMAGES = {
    "model_comparison.png",
    "roc_pr_curves.png",
    "confusion_matrices.png",
    "feature_importance.png",
    "benchmark_comparison.png",
}

DEMO_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "normal_payment",
        "label": "Normal Payment",
        "badge": "Low Risk Demo",
        "data": {
            "step": 120,
            "type": "PAYMENT",
            "amount": 1850.00,
            "oldbalanceOrg": 24500.00,
            "newbalanceOrig": 22650.00,
            "oldbalanceDest": 0.00,
            "newbalanceDest": 0.00,
        },
    },
    {
        "id": "suspicious_transfer",
        "label": "Large Transfer",
        "badge": "Review Demo",
        "data": {
            "step": 215,
            "type": "TRANSFER",
            "amount": 95000.00,
            "oldbalanceOrg": 110000.00,
            "newbalanceOrig": 15000.00,
            "oldbalanceDest": 0.00,
            "newbalanceDest": 0.00,
        },
    },
    {
        "id": "high_risk_cashout",
        "label": "Account Drain Cash-Out",
        "badge": "High Risk Demo",
        "data": {
            "step": 398,
            "type": "CASH_OUT",
            "amount": 420000.00,
            "oldbalanceOrg": 420000.00,
            "newbalanceOrig": 0.00,
            "oldbalanceDest": 15000.00,
            "newbalanceDest": 435000.00,
        },
    },
]


def load_metrics_report() -> Dict[str, Any]:
    report_path = REPORTS_DIR / "metrics.json"
    if not report_path.exists():
        return {}
    return json.loads(report_path.read_text(encoding="utf-8"))


def load_benchmarks_report() -> Dict[str, Any]:
    bench_path = REPORTS_DIR / "benchmarks.json"
    if not bench_path.exists():
        return {}
    return json.loads(bench_path.read_text(encoding="utf-8"))


def create_app(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.json.sort_keys = False

    service = FraudModelService.load(bundle_path)
    app.config["MODEL_SERVICE"] = service

    # Bounded in-memory stores for session-free demo history & batch downloads
    history: Deque[Dict[str, Any]] = deque(maxlen=250)
    batch_store: Dict[str, bytes] = {}
    batch_order: Deque[str] = deque(maxlen=10)

    def _record_history(result: Dict[str, Any], source: str = "Single Check", actual_label: Optional[int] = None) -> Dict[str, Any]:
        entry = {
            "id": uuid.uuid4().hex[:8].upper(),
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "source": source,
            "type": result["input"]["type"],
            "step": result["input"]["step"],
            "amount": result["input"]["amount"],
            "fraud_probability_pct": result["fraud_probability_pct"],
            "prediction_label": result["prediction_label"],
            "risk_level": result["risk_level"],
            "risk_class": result["risk_class"],
            "anomaly_percentile": result["anomaly_percentile"],
            "actual_label": actual_label,
        }
        history.appendleft(entry)
        return entry

    def _compute_dashboard_stats(report: Dict[str, Any]) -> Dict[str, Any]:
        analyzed = list(history)
        total_analyzed = len(analyzed)
        flagged = sum(1 for r in analyzed if r["risk_class"] in ("high", "medium"))
        high_risk = sum(1 for r in analyzed if r["risk_class"] == "high")
        medium_risk = sum(1 for r in analyzed if r["risk_class"] == "medium")
        low_risk = sum(1 for r in analyzed if r["risk_class"] == "low")
        detection_rate = round((high_risk / total_analyzed) * 100.0, 1) if total_analyzed else 0.0

        type_counts = {t: 0 for t in VALID_TRANSACTION_TYPES}
        type_flagged = {t: 0 for t in VALID_TRANSACTION_TYPES}
        for r in analyzed:
            t = r["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
            if r["risk_class"] in ("high", "medium"):
                type_flagged[t] = type_flagged.get(t, 0) + 1

        # If no live session predictions yet, also expose PaySim dataset distribution
        dataset_types = report.get("dataset", {}).get("type_distribution", {})

        return {
            "total_analyzed": total_analyzed,
            "flagged_count": flagged,
            "high_risk_count": high_risk,
            "medium_risk_count": medium_risk,
            "low_risk_count": low_risk,
            "detection_rate": detection_rate,
            "live_type_counts": type_counts,
            "live_type_flagged": type_flagged,
            "dataset_types": dataset_types,
            "recent_history": analyzed[:8],
        }

    # --------------------------------------------------------
    # SECURITY HEADERS & ERROR HANDLERS
    # --------------------------------------------------------

    @app.after_request
    def set_security_headers(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        return response

    @app.errorhandler(413)
    def file_too_large(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "File exceeds maximum allowed size (5 MB)."}), 413
        return render_template(
            "batch.html",
            error="Uploaded file exceeds the 5 MB limit.",
            summary=None,
            rows=[],
            batch_id=None,
            active_page="batch",
        ), 413

    @app.errorhandler(404)
    def not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Resource not found."}), 404
        return render_template("error.html", code=404, message="The requested page was not found."), 404

    @app.errorhandler(500)
    def internal_error(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return render_template(
            "error.html",
            code=500,
            message="An unexpected server error occurred. Please check your input and try again.",
        ), 500

    # --------------------------------------------------------
    # DASHBOARD
    # --------------------------------------------------------

    @app.route("/")
    def dashboard():
        report = load_metrics_report()
        stats = _compute_dashboard_stats(report)
        selected_name = report.get("selected_model", service.model_name)
        selected_metrics = (
            report.get("models", {}).get(selected_name, {}).get("test_metrics", {})
        )
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            stats=stats,
            report=report,
            selected_name=selected_name,
            selected_metrics=selected_metrics,
        )

    # --------------------------------------------------------
    # SINGLE TRANSACTION PREDICTION
    # --------------------------------------------------------

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        if request.method == "GET":
            return render_template(
                "index.html",
                active_page="predict",
                tx_types=VALID_TRANSACTION_TYPES,
                presets=DEMO_PRESETS,
                model_name=service.model_name,
                threshold=round(service.threshold, 4),
                error=None,
                form_values={},
            )

        form_values = request.form.to_dict(flat=True)
        actual_label: Optional[int] = None
        raw_actual = form_values.get("actual_label", "").strip()
        if raw_actual in ("0", "1"):
            actual_label = int(raw_actual)

        try:
            result = service.predict_one(form_values, include_explanation=True)
        except ValidationError as exc:
            return (
                render_template(
                    "index.html",
                    active_page="predict",
                    tx_types=VALID_TRANSACTION_TYPES,
                    presets=DEMO_PRESETS,
                    model_name=service.model_name,
                    threshold=round(service.threshold, 4),
                    error=str(exc),
                    form_values=form_values,
                ),
                400,
            )

        entry = _record_history(result, source="Single Check", actual_label=actual_label)
        return render_template(
            "result.html",
            active_page="predict",
            result=result,
            actual_label=actual_label,
            tx_id=entry["id"],
        )

    # --------------------------------------------------------
    # BATCH CSV UPLOAD & ANALYSIS
    # --------------------------------------------------------

    @app.route("/batch", methods=["GET", "POST"])
    def batch():
        if request.method == "GET":
            return render_template(
                "batch.html",
                active_page="batch",
                error=None,
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            )

        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return render_template(
                "batch.html",
                active_page="batch",
                error="Please select a CSV file to upload.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        filename = uploaded.filename.strip()
        if not filename.lower().endswith(".csv"):
            return render_template(
                "batch.html",
                active_page="batch",
                error="Only .csv files are permitted.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        raw_bytes = uploaded.read()
        if not raw_bytes:
            return render_template(
                "batch.html",
                active_page="batch",
                error="Uploaded CSV file is empty.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        try:
            text = raw_bytes.decode("utf-8-sig")
            df = pd.read_csv(io.StringIO(text))
        except Exception:
            return render_template(
                "batch.html",
                active_page="batch",
                error="Could not parse CSV. Ensure it is valid UTF-8 encoded CSV.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        if len(df) == 0:
            return render_template(
                "batch.html",
                active_page="batch",
                error="CSV contains no data rows.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        if len(df) > MAX_BATCH_ROWS:
            return render_template(
                "batch.html",
                active_page="batch",
                error=f"CSV has {len(df):,} rows, exceeding the maximum limit of {MAX_BATCH_ROWS:,} rows.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        missing_cols = [c for c in RAW_REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            return render_template(
                "batch.html",
                active_page="batch",
                error=f"CSV is missing required columns: {', '.join(missing_cols)}",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        # Validate every row strictly before inference
        validated_rows: List[Dict[str, Any]] = []
        actual_labels: List[Optional[int]] = []
        has_actual = "isFraud" in df.columns
        try:
            for idx, row in df.iterrows():
                cleaned = validate_transaction_dict(row.to_dict())
                validated_rows.append(cleaned)
                if has_actual:
                    raw_lbl = row.get("isFraud")
                    actual_labels.append(int(raw_lbl) if pd.notna(raw_lbl) and int(raw_lbl) in (0, 1) else None)
                else:
                    actual_labels.append(None)
        except (ValidationError, ValueError, TypeError) as exc:
            return render_template(
                "batch.html",
                active_page="batch",
                error=f"Row validation error: {exc}",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
            ), 400

        clean_df = pd.DataFrame(validated_rows)
        scored_df = service.predict_batch(clean_df)
        if has_actual:
            scored_df["actual_isFraud"] = actual_labels

        # Record summary entries into history (up to 50 most recent)
        for i in range(min(50, len(scored_df))):
            r = scored_df.iloc[i]
            prob_pct = float(r["fraud_probability_pct"])
            risk_cls = "high" if r["risk_level"] == "High Risk" else ("medium" if r["risk_level"] == "Medium Risk" else "low")
            history.appendleft(
                {
                    "id": uuid.uuid4().hex[:8].upper(),
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "source": "Batch CSV",
                    "type": str(r["type"]),
                    "step": int(r["step"]),
                    "amount": float(r["amount"]),
                    "fraud_probability_pct": round(prob_pct, 2),
                    "prediction_label": str(r["prediction_label"]),
                    "risk_level": str(r["risk_level"]),
                    "risk_class": risk_cls,
                    "anomaly_percentile": float(r["anomaly_percentile"]),
                    "actual_label": int(r["actual_isFraud"]) if has_actual and pd.notna(r["actual_isFraud"]) else None,
                }
            )

        # Build sanitized CSV for safe download (prevents formula injection)
        export_df = scored_df.copy()
        for col in export_df.select_dtypes(include=["object"]).columns:
            export_df[col] = export_df[col].map(sanitize_csv_cell)
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")

        batch_id = uuid.uuid4().hex[:12]
        if len(batch_order) >= batch_order.maxlen:
            oldest = batch_order.popleft()
            batch_store.pop(oldest, None)
        batch_order.append(batch_id)
        batch_store[batch_id] = csv_bytes

        high_cnt = int((scored_df["risk_level"] == "High Risk").sum())
        med_cnt = int((scored_df["risk_level"] == "Medium Risk").sum())
        low_cnt = int((scored_df["risk_level"] == "Low Risk").sum())

        eval_summary = None
        if has_actual and all(a is not None for a in actual_labels):
            from sklearn.metrics import precision_score, recall_score, f1_score

            y_t = [int(a) for a in actual_labels if a is not None]
            y_p = scored_df["is_fraud_pred"].astype(int).tolist()
            eval_summary = {
                "actual_fraud": sum(y_t),
                "predicted_fraud": sum(y_p),
                "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 4),
                "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4),
                "f1": round(float(f1_score(y_t, y_p, zero_division=0)), 4),
            }

        summary = {
            "filename": sanitize_csv_cell(filename),
            "total_rows": int(len(scored_df)),
            "high_risk": high_cnt,
            "medium_risk": med_cnt,
            "low_risk": low_cnt,
            "flagged_rate": round(((high_cnt + med_cnt) / len(scored_df)) * 100.0, 2),
            "avg_probability": round(float(scored_df["fraud_probability_pct"].mean()), 2),
            "eval_summary": eval_summary,
        }

        # Show top 100 highest-risk rows in the preview table
        preview_df = scored_df.sort_values("fraud_probability", ascending=False).head(100)
        preview_rows = preview_df.to_dict(orient="records")

        return render_template(
            "batch.html",
            active_page="batch",
            error=None,
            summary=summary,
            rows=preview_rows,
            batch_id=batch_id,
            required_columns=RAW_REQUIRED_COLUMNS,
            max_rows=MAX_BATCH_ROWS,
        )

    @app.route("/batch/download/<batch_id>")
    def download_batch(batch_id: str):
        data = batch_store.get(batch_id)
        if data is None:
            abort(404)
        return Response(
            data,
            mimetype="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="fraud_report_{batch_id}.csv"'
            },
        )

    # --------------------------------------------------------
    # MODEL PERFORMANCE & HISTORY
    # --------------------------------------------------------

    @app.route("/models")
    def models_page():
        report = load_metrics_report()
        benchmarks = load_benchmarks_report()
        return render_template(
            "models.html",
            active_page="models",
            report=report,
            benchmarks=benchmarks,
            images=sorted(ALLOWED_REPORT_IMAGES),
        )

    @app.route("/reports/<filename>")
    def report_image(filename: str):
        if filename not in ALLOWED_REPORT_IMAGES:
            abort(404)
        return send_from_directory(REPORTS_DIR, filename)

    @app.route("/history")
    def history_page():
        risk_filter = request.args.get("risk", "").strip().lower()
        type_filter = request.args.get("type", "").strip().upper()
        query = request.args.get("q", "").strip().lower()

        rows = list(history)
        if risk_filter in ("high", "medium", "low"):
            rows = [r for r in rows if r["risk_class"] == risk_filter]
        if type_filter in VALID_TRANSACTION_TYPES:
            rows = [r for r in rows if r["type"] == type_filter]
        if query:
            rows = [
                r for r in rows
                if query in r["id"].lower()
                or query in r["type"].lower()
                or query in r["source"].lower()
                or query in r["prediction_label"].lower()
            ]

        return render_template(
            "history.html",
            active_page="history",
            rows=rows,
            total_unfiltered=len(history),
            tx_types=VALID_TRANSACTION_TYPES,
            filters={"risk": risk_filter, "type": type_filter, "q": query},
        )

    # --------------------------------------------------------
    # JSON REST API
    # --------------------------------------------------------

    @app.route("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "model_name": service.model_name,
                "version": service.bundle.get("version", "2.0.0"),
            }
        )

    @app.route("/api/model-info")
    def api_model_info():
        report = load_metrics_report()
        return jsonify(
            {
                "model_name": service.model_name,
                "threshold": round(service.threshold, 4),
                "required_fields": RAW_REQUIRED_COLUMNS,
                "valid_types": VALID_TRANSACTION_TYPES,
                "report": report,
            }
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        include_exp = bool(payload.pop("include_explanation", True)) if isinstance(payload, dict) else True
        try:
            result = service.predict_one(payload, include_explanation=include_exp)
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400

        entry = _record_history(result, source="REST API")
        result["transaction_id"] = entry["id"]
        return jsonify(result), 200

    return app


app = create_app()


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=debug_mode)
