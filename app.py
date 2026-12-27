"""
Fraud Intelligence & Investigation Platform — Flask App & REST API (v2.1)

Modules:
  - Overview dashboard (live replay KPIs + session telemetry + alerts)
  - Live Monitoring (incremental background PaySim 550K replay engine)
  - Dataset Lab (single transaction check + chunk-based streaming CSV batch processing)
  - Fraud Investigations (alert queue, SHAP investigation detail, SQLite case management)
  - Model Intelligence (metrics, ROC/PR curves, confusion matrices, 5-set ablation, data drift)
  - Transaction History (searchable, filterable session log)
  - REST API (/api/health, /api/model-info, /api/predict, /api/replay/*, /api/cases)
"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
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
    DEFAULT_DATA_PATH,
    RAW_REQUIRED_COLUMNS,
    REPORTS_DIR,
    VALID_TRANSACTION_TYPES,
    FraudModelService,
    ValidationError,
    sanitize_csv_cell,
    validate_transaction_dict,
)
from investigation_store import (
    DEFAULT_DB_PATH,
    STATUS_LABELS,
    VALID_STATUSES,
    InvestigationStore,
)
from replay_engine import (
    ALLOWED_SPEEDS,
    DEFAULT_REPLAY_META,
    DEFAULT_REPLAY_PATH,
    ReplayEngine,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB (streamed in chunks, max 10,000 rows)
DEFAULT_CHUNK_SIZE = 2_000
MAX_BATCH_ROWS = 10_000
UPLOADS_DIR = BASE_DIR / "uploads"

ALLOWED_REPORT_IMAGES = {
    "model_comparison.png",
    "roc_pr_curves.png",
    "confusion_matrices.png",
    "feature_importance.png",
    "benchmark_comparison.png",
    "ablation_comparison.png",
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


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _compute_training_reference() -> Dict[str, Any]:
    """Reference distribution stats from the 5K training sample for data-drift comparison."""
    if not DEFAULT_DATA_PATH.exists():
        return {}
    try:
        df = pd.read_csv(DEFAULT_DATA_PATH, usecols=["type", "amount", "isFraud"])
        shares = (df["type"].value_counts(normalize=True) * 100.0).round(2).to_dict()
        return {
            "total_rows": int(len(df)),
            "fraud_rate_pct": round(float(df["isFraud"].mean() * 100.0), 2),
            "amount_mean": round(float(df["amount"].mean()), 2),
            "amount_std": round(float(df["amount"].std()), 2),
            "type_shares": shares,
        }
    except Exception:
        return {}


def create_app(
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    replay_path: Path = DEFAULT_REPLAY_PATH,
    replay_meta_path: Path = DEFAULT_REPLAY_META,
) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.json.sort_keys = False

    service = FraudModelService.load(bundle_path)
    store = InvestigationStore(db_path=db_path)
    replay = ReplayEngine(service=service, csv_path=replay_path, meta_path=replay_meta_path)
    train_ref = _compute_training_reference()

    app.config["MODEL_SERVICE"] = service
    app.config["INVESTIGATION_STORE"] = store
    app.config["REPLAY_ENGINE"] = replay

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    history: Deque[Dict[str, Any]] = deque(maxlen=300)
    tx_lookup: Dict[str, Dict[str, Any]] = {}
    tx_lookup_order: Deque[str] = deque(maxlen=500)
    batch_files: Dict[str, Path] = {}
    batch_order: Deque[str] = deque(maxlen=10)

    def _register_tx(record: Dict[str, Any]) -> None:
        tid = record["tx_id"]
        if len(tx_lookup_order) >= tx_lookup_order.maxlen:
            old = tx_lookup_order.popleft()
            tx_lookup.pop(old, None)
        tx_lookup_order.append(tid)
        tx_lookup[tid] = record

    def _record_history(
        result: Dict[str, Any],
        source: str = "Single Check",
        actual_label: Optional[int] = None,
    ) -> Dict[str, Any]:
        tx_id = f"TX-{uuid.uuid4().hex[:8].upper()}"
        entry = {
            "id": tx_id,
            "tx_id": tx_id,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "source": source,
            "type": result["input"]["type"],
            "step": result["input"]["step"],
            "amount": result["input"]["amount"],
            "oldbalanceOrg": result["input"]["oldbalanceOrg"],
            "newbalanceOrig": result["input"]["newbalanceOrig"],
            "oldbalanceDest": result["input"]["oldbalanceDest"],
            "newbalanceDest": result["input"]["newbalanceDest"],
            "fraud_probability_pct": result["fraud_probability_pct"],
            "prediction_label": result["prediction_label"],
            "risk_level": result["risk_level"],
            "risk_class": result["risk_class"],
            "is_fraud_pred": result["is_fraud_pred"],
            "anomaly_percentile": result["anomaly_percentile"],
            "actual_label": actual_label,
        }
        history.appendleft(entry)
        _register_tx(entry)
        return entry

    def _find_tx(tx_id: str) -> Optional[Dict[str, Any]]:
        if tx_id in tx_lookup:
            return tx_lookup[tx_id]
        r_tx = replay.get_transaction(tx_id)
        if r_tx is not None:
            return r_tx
        c_tx = store.find_case_by_tx_id(tx_id)
        if c_tx is not None:
            return {
                "tx_id": c_tx["tx_id"],
                "source": c_tx["source"],
                "step": c_tx["step"],
                "type": c_tx["tx_type"],
                "amount": c_tx["amount"],
                "oldbalanceOrg": c_tx["oldbalanceOrg"],
                "newbalanceOrig": c_tx["newbalanceOrig"],
                "oldbalanceDest": c_tx["oldbalanceDest"],
                "newbalanceDest": c_tx["newbalanceDest"],
                "actual_label": c_tx["actual_label"],
            }
        return None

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
            return jsonify({"error": "File exceeds maximum allowed size (10 MB)."}), 413
        return render_template(
            "batch.html",
            active_page="lab",
            error="Uploaded file exceeds the 10 MB limit.",
            summary=None,
            rows=[],
            batch_id=None,
            required_columns=RAW_REQUIRED_COLUMNS,
            max_rows=MAX_BATCH_ROWS,
            chunk_size=DEFAULT_CHUNK_SIZE,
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
    # 1. OVERVIEW DASHBOARD
    # --------------------------------------------------------

    @app.route("/")
    def dashboard():
        report = _load_json(REPORTS_DIR / "metrics.json")
        replay_state = replay.get_state()
        case_counts = store.summary_counts()
        analyzed = list(history)

        total_analyzed = len(analyzed) + replay_state["processed"]
        high_risk = sum(1 for r in analyzed if r["risk_class"] == "high") + replay_state["high_risk_count"]
        medium_risk = sum(1 for r in analyzed if r["risk_class"] == "medium") + replay_state["medium_risk_count"]
        low_risk = sum(1 for r in analyzed if r["risk_class"] == "low") + replay_state["low_risk_count"]
        flagged = high_risk + medium_risk
        detection_rate = round((flagged / total_analyzed) * 100.0, 2) if total_analyzed else 0.0

        type_counts = {t: replay_state["type_counts"].get(t, 0) for t in VALID_TRANSACTION_TYPES}
        type_flagged = {t: replay_state["type_flagged"].get(t, 0) for t in VALID_TRANSACTION_TYPES}
        for r in analyzed:
            t = r["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
            if r["risk_class"] in ("high", "medium"):
                type_flagged[t] = type_flagged.get(t, 0) + 1

        recent_alerts = replay_state["recent_alerts"][:6] or [
            r for r in analyzed if r["risk_class"] in ("high", "medium")
        ][:6]

        selected_name = report.get("selected_model", service.model_name)
        selected_metrics = report.get("models", {}).get(selected_name, {}).get("test_metrics", {})

        stats = {
            "total_analyzed": total_analyzed,
            "flagged_count": flagged,
            "high_risk_count": high_risk,
            "medium_risk_count": medium_risk,
            "low_risk_count": low_risk,
            "detection_rate": detection_rate,
            "live_type_counts": type_counts,
            "live_type_flagged": type_flagged,
            "dataset_types": report.get("dataset", {}).get("type_distribution", {}),
            "recent_alerts": recent_alerts,
            "recent_history": analyzed[:6],
        }

        return render_template(
            "dashboard.html",
            active_page="dashboard",
            stats=stats,
            replay_state=replay_state,
            case_counts=case_counts,
            report=report,
            selected_name=selected_name,
            selected_metrics=selected_metrics,
        )

    # --------------------------------------------------------
    # 2. LIVE MONITORING (PAYSIM 550K REPLAY)
    # --------------------------------------------------------

    @app.route("/monitoring")
    def monitoring():
        state = replay.get_state()
        replay_meta = _load_json(replay_meta_path)
        return render_template(
            "monitoring.html",
            active_page="monitoring",
            state=state,
            replay_meta=replay_meta,
            allowed_speeds=ALLOWED_SPEEDS,
        )

    @app.route("/api/replay/status")
    def api_replay_status():
        return jsonify(replay.get_state())

    @app.route("/api/replay/start", methods=["POST"])
    def api_replay_start():
        body = request.get_json(silent=True) or {}
        speed = body.get("speed")
        try:
            speed_int = int(speed) if speed is not None else None
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid speed value."}), 400
        return jsonify(replay.start(speed_tps=speed_int))

    @app.route("/api/replay/pause", methods=["POST"])
    def api_replay_pause():
        return jsonify(replay.pause())

    @app.route("/api/replay/resume", methods=["POST"])
    def api_replay_resume():
        return jsonify(replay.resume())

    @app.route("/api/replay/stop", methods=["POST"])
    def api_replay_stop():
        return jsonify(replay.stop())

    @app.route("/api/replay/restart", methods=["POST"])
    def api_replay_restart():
        body = request.get_json(silent=True) or {}
        speed = body.get("speed")
        try:
            speed_int = int(speed) if speed is not None else None
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid speed value."}), 400
        return jsonify(replay.restart(speed_tps=speed_int))

    @app.route("/api/replay/speed", methods=["POST"])
    def api_replay_speed():
        body = request.get_json(silent=True) or {}
        try:
            speed_int = int(body.get("speed"))
            return jsonify(replay.set_speed(speed_int))
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/replay/alerts")
    def api_replay_alerts():
        risk = request.args.get("risk", "").strip().lower()
        tx_type = request.args.get("type", "").strip().upper()
        limit = request.args.get("limit", "100")
        try:
            lim = int(limit)
        except ValueError:
            lim = 100
        return jsonify({"alerts": replay.get_alerts(risk_class=risk, tx_type=tx_type, limit=lim)})

    # --------------------------------------------------------
    # 3. DATASET LAB (SINGLE CHECK + CHUNKED STREAMING CSV)
    # --------------------------------------------------------

    @app.route("/dataset-lab")
    def dataset_lab():
        return redirect(url_for("batch"))

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        if request.method == "GET":
            return render_template(
                "index.html",
                active_page="lab",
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
                    active_page="lab",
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
            active_page="lab",
            result=result,
            actual_label=actual_label,
            tx_id=entry["id"],
        )

    @app.route("/batch", methods=["GET", "POST"])
    def batch():
        if request.method == "GET":
            return render_template(
                "batch.html",
                active_page="lab",
                error=None,
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
                chunk_size=DEFAULT_CHUNK_SIZE,
            )

        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return render_template(
                "batch.html",
                active_page="lab",
                error="Please select a CSV file to upload.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
                chunk_size=DEFAULT_CHUNK_SIZE,
            ), 400

        filename = uploaded.filename.strip()
        if not filename.lower().endswith(".csv"):
            return render_template(
                "batch.html",
                active_page="lab",
                error="Only .csv files are permitted.",
                summary=None,
                rows=[],
                batch_id=None,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
                chunk_size=DEFAULT_CHUNK_SIZE,
            ), 400

        # Stream upload to a temporary file on disk (avoids loading entire CSV in RAM)
        tmp_in = None
        chunk_iter = None
        batch_id = uuid.uuid4().hex[:12]
        out_csv_path = UPLOADS_DIR / f"fraud_report_{batch_id}.csv"
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".csv", dir=str(UPLOADS_DIR), delete=False
            ) as tf:
                tmp_in = Path(tf.name)
                uploaded.save(tf)

            if tmp_in.stat().st_size == 0:
                return render_template(
                    "batch.html",
                    active_page="lab",
                    error="Uploaded CSV file is empty.",
                    summary=None,
                    rows=[],
                    batch_id=None,
                    required_columns=RAW_REQUIRED_COLUMNS,
                    max_rows=MAX_BATCH_ROWS,
                    chunk_size=DEFAULT_CHUNK_SIZE,
                ), 400

            try:
                chunk_iter = pd.read_csv(
                    tmp_in, chunksize=DEFAULT_CHUNK_SIZE, encoding="utf-8-sig"
                )
            except Exception:
                return render_template(
                    "batch.html",
                    active_page="lab",
                    error="Could not parse CSV. Ensure it is valid UTF-8 encoded CSV.",
                    summary=None,
                    rows=[],
                    batch_id=None,
                    required_columns=RAW_REQUIRED_COLUMNS,
                    max_rows=MAX_BATCH_ROWS,
                    chunk_size=DEFAULT_CHUNK_SIZE,
                ), 400

            total_rows = 0
            chunks_processed = 0
            high_cnt = 0
            med_cnt = 0
            low_cnt = 0
            prob_sum = 0.0
            has_actual = False
            eval_tp = eval_fp = eval_tn = eval_fn = 0
            preview_pool: List[Dict[str, Any]] = []
            wrote_header = False

            for chunk_df in chunk_iter:
                if chunks_processed == 0:
                    missing_cols = [c for c in RAW_REQUIRED_COLUMNS if c not in chunk_df.columns]
                    if missing_cols:
                        return render_template(
                            "batch.html",
                            active_page="lab",
                            error=f"CSV is missing required columns: {', '.join(missing_cols)}",
                            summary=None,
                            rows=[],
                            batch_id=None,
                            required_columns=RAW_REQUIRED_COLUMNS,
                            max_rows=MAX_BATCH_ROWS,
                            chunk_size=DEFAULT_CHUNK_SIZE,
                        ), 400
                    has_actual = "isFraud" in chunk_df.columns

                if total_rows + len(chunk_df) > MAX_BATCH_ROWS:
                    return render_template(
                        "batch.html",
                        active_page="lab",
                        error=f"CSV exceeds maximum allowed limit of {MAX_BATCH_ROWS:,} rows.",
                        summary=None,
                        rows=[],
                        batch_id=None,
                        required_columns=RAW_REQUIRED_COLUMNS,
                        max_rows=MAX_BATCH_ROWS,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                    ), 400

                # Validate types strictly per chunk
                clean_rows: List[Dict[str, Any]] = []
                actual_labels: List[Optional[int]] = []
                try:
                    for _, row in chunk_df.iterrows():
                        clean_rows.append(validate_transaction_dict(row.to_dict()))
                        if has_actual:
                            rv = row.get("isFraud")
                            actual_labels.append(int(rv) if pd.notna(rv) and int(rv) in (0, 1) else None)
                except (ValidationError, ValueError, TypeError) as exc:
                    return render_template(
                        "batch.html",
                        active_page="lab",
                        error=f"Row validation error in chunk {chunks_processed + 1}: {exc}",
                        summary=None,
                        rows=[],
                        batch_id=None,
                        required_columns=RAW_REQUIRED_COLUMNS,
                        max_rows=MAX_BATCH_ROWS,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                    ), 400

                clean_df = pd.DataFrame(clean_rows)
                scored_df = service.predict_batch(clean_df)
                if has_actual:
                    scored_df["actual_isFraud"] = actual_labels
                    for act_v, pred_v in zip(actual_labels, scored_df["is_fraud_pred"].astype(int).tolist()):
                        if act_v is None:
                            continue
                        if act_v == 1 and pred_v == 1:
                            eval_tp += 1
                        elif act_v == 0 and pred_v == 1:
                            eval_fp += 1
                        elif act_v == 0 and pred_v == 0:
                            eval_tn += 1
                        else:
                            eval_fn += 1

                # Sanitize output cells against spreadsheet formula injection
                export_df = scored_df.copy()
                for col in export_df.select_dtypes(include=["object"]).columns:
                    export_df[col] = export_df[col].map(sanitize_csv_cell)
                export_df.to_csv(
                    out_csv_path,
                    mode="a",
                    index=False,
                    header=not wrote_header,
                    encoding="utf-8",
                )
                wrote_header = True

                total_rows += len(scored_df)
                chunks_processed += 1
                high_cnt += int((scored_df["risk_level"] == "High Risk").sum())
                med_cnt += int((scored_df["risk_level"] == "Medium Risk").sum())
                low_cnt += int((scored_df["risk_level"] == "Low Risk").sum())
                prob_sum += float(scored_df["fraud_probability_pct"].sum())

                top_chunk = scored_df.sort_values("fraud_probability", ascending=False).head(50)
                preview_pool.extend(top_chunk.to_dict(orient="records"))
                preview_pool.sort(key=lambda r: float(r["fraud_probability"]), reverse=True)
                preview_pool = preview_pool[:100]

            if total_rows == 0:
                if out_csv_path.exists():
                    out_csv_path.unlink(missing_ok=True)
                return render_template(
                    "batch.html",
                    active_page="lab",
                    error="CSV contains no data rows.",
                    summary=None,
                    rows=[],
                    batch_id=None,
                    required_columns=RAW_REQUIRED_COLUMNS,
                    max_rows=MAX_BATCH_ROWS,
                    chunk_size=DEFAULT_CHUNK_SIZE,
                ), 400

            # Register sanitized download file with bounded retention
            if len(batch_order) >= batch_order.maxlen:
                oldest = batch_order.popleft()
                old_path = batch_files.pop(oldest, None)
                if old_path and old_path.exists():
                    old_path.unlink(missing_ok=True)
            batch_order.append(batch_id)
            batch_files[batch_id] = out_csv_path

            # Add top preview rows to session history
            for r in preview_pool[:25]:
                risk_cls = "high" if r["risk_level"] == "High Risk" else ("medium" if r["risk_level"] == "Medium Risk" else "low")
                tid = f"CSV-{uuid.uuid4().hex[:7].upper()}"
                rec = {
                    "id": tid,
                    "tx_id": tid,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "source": "Dataset Lab",
                    "type": str(r["type"]),
                    "step": int(r["step"]),
                    "amount": float(r["amount"]),
                    "oldbalanceOrg": float(r["oldbalanceOrg"]),
                    "newbalanceOrig": float(r["newbalanceOrig"]),
                    "oldbalanceDest": float(r["oldbalanceDest"]),
                    "newbalanceDest": float(r["newbalanceDest"]),
                    "fraud_probability_pct": round(float(r["fraud_probability_pct"]), 2),
                    "prediction_label": str(r["prediction_label"]),
                    "risk_level": str(r["risk_level"]),
                    "risk_class": risk_cls,
                    "is_fraud_pred": int(r["is_fraud_pred"]),
                    "anomaly_percentile": float(r["anomaly_percentile"]),
                    "actual_label": int(r["actual_isFraud"]) if has_actual and pd.notna(r.get("actual_isFraud")) else None,
                }
                history.appendleft(rec)
                _register_tx(rec)

            eval_summary = None
            if has_actual and (eval_tp + eval_fp + eval_tn + eval_fn) > 0:
                prec = eval_tp / (eval_tp + eval_fp) if (eval_tp + eval_fp) else 0.0
                rec = eval_tp / (eval_tp + eval_fn) if (eval_tp + eval_fn) else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
                eval_summary = {
                    "actual_fraud": eval_tp + eval_fn,
                    "predicted_fraud": eval_tp + eval_fp,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                }

            summary = {
                "filename": sanitize_csv_cell(filename),
                "total_rows": total_rows,
                "chunks_processed": chunks_processed,
                "chunk_size": DEFAULT_CHUNK_SIZE,
                "high_risk": high_cnt,
                "medium_risk": med_cnt,
                "low_risk": low_cnt,
                "flagged_rate": round(((high_cnt + med_cnt) / total_rows) * 100.0, 2),
                "avg_probability": round(prob_sum / total_rows, 2),
                "eval_summary": eval_summary,
            }

            return render_template(
                "batch.html",
                active_page="lab",
                error=None,
                summary=summary,
                rows=preview_pool,
                batch_id=batch_id,
                required_columns=RAW_REQUIRED_COLUMNS,
                max_rows=MAX_BATCH_ROWS,
                chunk_size=DEFAULT_CHUNK_SIZE,
            )
        finally:
            if chunk_iter is not None:
                try:
                    chunk_iter.close()
                except Exception:
                    pass
            if tmp_in is not None and tmp_in.exists():
                tmp_in.unlink(missing_ok=True)

    @app.route("/batch/download/<batch_id>")
    def download_batch(batch_id: str):
        path = batch_files.get(batch_id)
        if path is None or not path.exists():
            abort(404)
        return send_from_directory(
            path.parent,
            path.name,
            as_attachment=True,
            download_name=f"fraud_report_{batch_id}.csv",
            mimetype="text/csv",
        )

    # --------------------------------------------------------
    # 4. FRAUD INVESTIGATIONS & CASE MANAGEMENT (SQLite)
    # --------------------------------------------------------

    @app.route("/investigations")
    def investigations():
        risk_f = request.args.get("risk", "").strip().lower()
        type_f = request.args.get("type", "").strip().upper()
        status_f = request.args.get("status", "").strip().lower()
        query_f = request.args.get("q", "").strip()

        cases = store.list_cases(status=status_f, risk_class=risk_f, tx_type=type_f, query=query_f)
        case_counts = store.summary_counts()
        alert_queue = replay.get_alerts(risk_class=risk_f, tx_type=type_f, limit=60)
        # Also include flagged single/batch transactions
        session_alerts = [
            r for r in history if r["risk_class"] in ("high", "medium")
            and (not risk_f or r["risk_class"] == risk_f)
            and (not type_f or r["type"] == type_f)
        ][:40]
        combined_alerts = (alert_queue + session_alerts)[:80]

        return render_template(
            "investigations.html",
            active_page="investigations",
            alerts=combined_alerts,
            cases=cases,
            case_counts=case_counts,
            tx_types=VALID_TRANSACTION_TYPES,
            statuses=VALID_STATUSES,
            status_labels=STATUS_LABELS,
            filters={"risk": risk_f, "type": type_f, "status": status_f, "q": query_f},
        )

    @app.route("/investigate/<tx_id>")
    def investigate_tx(tx_id: str):
        tx = _find_tx(tx_id)
        if tx is None:
            abort(404)
        # Re-run model + SHAP cleanly without passing actual_label
        feature_payload = {col: tx[col] for col in RAW_REQUIRED_COLUMNS}
        result = service.predict_one(feature_payload, include_explanation=True)
        existing_case = store.find_case_by_tx_id(tx_id)
        return render_template(
            "investigation_detail.html",
            active_page="investigations",
            tx_id=tx_id,
            source=tx.get("source", "Live Replay"),
            actual_label=tx.get("actual_label"),
            result=result,
            case=existing_case,
            statuses=VALID_STATUSES,
            status_labels=STATUS_LABELS,
        )

    @app.route("/cases/create", methods=["POST"])
    def create_case():
        tx_id = request.form.get("tx_id", "").strip()
        note = request.form.get("note", "").strip()
        tx = _find_tx(tx_id)
        if tx is None:
            abort(404)
        feature_payload = {col: tx[col] for col in RAW_REQUIRED_COLUMNS}
        scored = service.predict_one(feature_payload, include_explanation=False)
        case = store.create_case(
            {
                "tx_id": tx_id,
                "source": tx.get("source", "Live Replay"),
                **scored["input"],
                "fraud_probability_pct": scored["fraud_probability_pct"],
                "prediction_label": scored["prediction_label"],
                "risk_level": scored["risk_level"],
                "risk_class": scored["risk_class"],
                "anomaly_percentile": scored["anomaly_percentile"],
                "actual_label": tx.get("actual_label"),
            },
            initial_note=note,
        )
        return redirect(url_for("case_detail", case_id=case["id"]))

    @app.route("/cases/<case_id>")
    def case_detail(case_id: str):
        case = store.get_case(case_id)
        if case is None:
            abort(404)
        feature_payload = {
            "step": case["step"],
            "type": case["tx_type"],
            "amount": case["amount"],
            "oldbalanceOrg": case["oldbalanceOrg"],
            "newbalanceOrig": case["newbalanceOrig"],
            "oldbalanceDest": case["oldbalanceDest"],
            "newbalanceDest": case["newbalanceDest"],
        }
        result = service.predict_one(feature_payload, include_explanation=True)
        return render_template(
            "investigation_detail.html",
            active_page="investigations",
            tx_id=case["tx_id"],
            source=case["source"],
            actual_label=case["actual_label"],
            result=result,
            case=case,
            statuses=VALID_STATUSES,
            status_labels=STATUS_LABELS,
        )

    @app.route("/cases/<case_id>/status", methods=["POST"])
    def update_case_status(case_id: str):
        new_status = request.form.get("status", "").strip().lower()
        note = request.form.get("note", "").strip()
        try:
            updated = store.update_status(case_id, new_status, note=note)
        except ValueError:
            abort(400)
        if updated is None:
            abort(404)
        return redirect(url_for("case_detail", case_id=case_id))

    @app.route("/cases/<case_id>/note", methods=["POST"])
    def add_case_note(case_id: str):
        note = request.form.get("note", "").strip()
        try:
            updated = store.add_note(case_id, note)
        except ValueError:
            return redirect(url_for("case_detail", case_id=case_id))
        if updated is None:
            abort(404)
        return redirect(url_for("case_detail", case_id=case_id))

    @app.route("/api/cases", methods=["GET", "POST"])
    def api_cases():
        if request.method == "GET":
            return jsonify(
                {
                    "summary": store.summary_counts(),
                    "cases": store.list_cases(
                        status=request.args.get("status", ""),
                        risk_class=request.args.get("risk", ""),
                        tx_type=request.args.get("type", ""),
                        query=request.args.get("q", ""),
                    ),
                }
            )
        body = request.get_json(silent=True) or {}
        try:
            cleaned = validate_transaction_dict(body)
        except ValidationError as exc:
            return jsonify({"error": str(exc)}), 400
        scored = service.predict_one(cleaned, include_explanation=False)
        case = store.create_case(
            {
                "tx_id": body.get("tx_id") or f"API-{uuid.uuid4().hex[:8].upper()}",
                "source": body.get("source", "REST API"),
                **scored["input"],
                "fraud_probability_pct": scored["fraud_probability_pct"],
                "prediction_label": scored["prediction_label"],
                "risk_level": scored["risk_level"],
                "risk_class": scored["risk_class"],
                "anomaly_percentile": scored["anomaly_percentile"],
                "actual_label": body.get("actual_label"),
            },
            initial_note=str(body.get("note", "")),
        )
        return jsonify(case), 201

    # --------------------------------------------------------
    # 5. MODEL INTELLIGENCE & DRIFT MONITOR
    # --------------------------------------------------------

    @app.route("/models")
    def models_page():
        report = _load_json(REPORTS_DIR / "metrics.json")
        benchmarks = _load_json(REPORTS_DIR / "benchmarks.json")
        ablation = _load_json(REPORTS_DIR / "ablation_results.json")
        replay_state = replay.get_state()

        # Data drift comparison (feature distribution only, NOT concept drift!)
        drift_rows = []
        if train_ref and replay_state["processed"] > 0:
            for t in VALID_TRANSACTION_TYPES:
                ref_pct = float(train_ref["type_shares"].get(t, 0.0))
                rep_pct = float(replay_state["type_shares"].get(t, 0.0))
                drift_rows.append(
                    {
                        "feature": f"Type share: {t}",
                        "reference": f"{ref_pct:.2f}%",
                        "replay": f"{rep_pct:.2f}%",
                        "delta": f"{rep_pct - ref_pct:+.2f} pp",
                    }
                )
            amt_delta = replay_state["amount_mean"] - train_ref["amount_mean"]
            drift_rows.append(
                {
                    "feature": "Mean Transaction Amount",
                    "reference": f"{train_ref['amount_mean']:,.2f}",
                    "replay": f"{replay_state['amount_mean']:,.2f}",
                    "delta": f"{amt_delta:+,.2f}",
                }
            )

        return render_template(
            "models.html",
            active_page="models",
            report=report,
            benchmarks=benchmarks,
            ablation=ablation,
            train_ref=train_ref,
            replay_state=replay_state,
            drift_rows=drift_rows,
            images=sorted(ALLOWED_REPORT_IMAGES),
        )

    @app.route("/reports/<filename>")
    def report_image(filename: str):
        if filename not in ALLOWED_REPORT_IMAGES:
            abort(404)
        return send_from_directory(REPORTS_DIR, filename)

    # --------------------------------------------------------
    # 6. TRANSACTION HISTORY
    # --------------------------------------------------------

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
    # CORE REST API
    # --------------------------------------------------------

    @app.route("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "model_name": service.model_name,
                "version": "2.1.0",
                "replay_status": replay.get_state()["status"],
                "cases_total": store.summary_counts()["total"],
            }
        )

    @app.route("/api/model-info")
    def api_model_info():
        report = _load_json(REPORTS_DIR / "metrics.json")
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
