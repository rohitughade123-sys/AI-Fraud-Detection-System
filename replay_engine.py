"""
Incremental background PaySim live replay engine.

Reads data/paysim_replay_550k.csv line-by-line in small batches without
loading the entire dataset into RAM. Strictly isolates ground-truth `isFraud`
labels from model inference (labels are used ONLY for post-prediction evaluation).

Thread-safe lifecycle: start, pause, resume, stop, restart, set_speed.
Guarantees at most ONE active background worker thread.
"""

from __future__ import annotations

import csv
import json
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import pandas as pd

from fraud_pipeline import (
    BASE_DIR,
    RAW_REQUIRED_COLUMNS,
    VALID_TRANSACTION_TYPES,
    FraudModelService,
)

DEFAULT_REPLAY_PATH = BASE_DIR / "data" / "paysim_5k.csv"
DEFAULT_REPLAY_META = BASE_DIR / "data" / "sampling_metadata.json"
ALLOWED_SPEEDS = [5, 10, 50, 100, 250]


class ReplayEngine:
    def __init__(
        self,
        service: FraudModelService,
        csv_path: Path = DEFAULT_REPLAY_PATH,
        meta_path: Path = DEFAULT_REPLAY_META,
        recent_limit: int = 200,
        alerts_limit: int = 300,
    ) -> None:
        self.service = service
        self.csv_path = Path(csv_path)
        self.meta_path = Path(meta_path)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set == running (not paused)
        self._worker: Optional[threading.Thread] = None
        self._generation = 0

        self.recent_txs: Deque[Dict[str, Any]] = deque(maxlen=recent_limit)
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=alerts_limit)
        self.tx_index: Dict[str, Dict[str, Any]] = {}
        self.tx_index_order: Deque[str] = deque(maxlen=1000)
        self.throughput_series: Deque[Dict[str, Any]] = deque(maxlen=60)

        self._total_rows = self._load_total_rows()
        self._reset_counters_locked(speed_tps=10)

    def _load_total_rows(self) -> int:
        if self.csv_path.exists():
            try:
                with self.csv_path.open("r", encoding="utf-8") as f:
                    return max(0, sum(1 for _ in f) - 1)
            except Exception:
                return 0
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                sampled = meta.get("sampled_dataset", {})
                return int(sampled.get("total_rows", meta.get("total_rows", 0)))
            except Exception:
                pass
        return 0

    def _reset_counters_locked(self, speed_tps: int) -> None:
        self.status = "idle"
        self.error_message = ""
        self.target_tps = speed_tps if speed_tps in ALLOWED_SPEEDS else 10
        self.processed = 0
        self.high_risk_count = 0
        self.medium_risk_count = 0
        self.low_risk_count = 0
        self.flagged_count = 0
        self.type_counts: Counter = Counter({t: 0 for t in VALID_TRANSACTION_TYPES})
        self.type_flagged: Counter = Counter({t: 0 for t in VALID_TRANSACTION_TYPES})
        # Strictly separated post-prediction ground-truth evaluation
        self.eval_tp = 0
        self.eval_fp = 0
        self.eval_tn = 0
        self.eval_fn = 0
        self.eval_available = False
        # Data drift tracking (running amount sum/sq-sum for mean/std)
        self._amount_sum = 0.0
        self._amount_sq_sum = 0.0
        self._start_wall: Optional[float] = None
        self._paused_accum = 0.0
        self._pause_started: Optional[float] = None
        self.last_step = 0
        self.actual_tps = 0.0
        self.recent_txs.clear()
        self.alerts.clear()
        self.tx_index.clear()
        self.tx_index_order.clear()
        self.throughput_series.clear()

    def _elapsed_locked(self) -> float:
        if self._start_wall is None:
            return 0.0
        now = time.monotonic()
        paused_extra = (now - self._pause_started) if self._pause_started else 0.0
        return max(0.0, now - self._start_wall - self._paused_accum - paused_extra)

    def _stop_worker_locked(self) -> Optional[threading.Thread]:
        self._generation += 1
        self._stop_event.set()
        self._pause_event.set()
        worker = self._worker
        self._worker = None
        return worker

    def _join_old(self, worker: Optional[threading.Thread]) -> None:
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=2.0)

    def start(self, speed_tps: Optional[int] = None) -> Dict[str, Any]:
        if not self.csv_path.exists():
            with self._lock:
                self.status = "error"
                self.error_message = f"Replay dataset not found: {self.csv_path.name}"
            return self.get_state()

        old_worker = None
        with self._lock:
            if self.status == "running" and self._worker and self._worker.is_alive():
                if speed_tps in ALLOWED_SPEEDS:
                    self.target_tps = int(speed_tps)  # type: ignore[arg-type]
                return self.get_state_locked()
            if self.status == "paused" and self._worker and self._worker.is_alive():
                if speed_tps in ALLOWED_SPEEDS:
                    self.target_tps = int(speed_tps)  # type: ignore[arg-type]
                self._resume_locked()
                return self.get_state_locked()

            old_worker = self._stop_worker_locked()
            chosen_speed = int(speed_tps) if speed_tps in ALLOWED_SPEEDS else self.target_tps
            self._reset_counters_locked(speed_tps=chosen_speed)
            self._stop_event = threading.Event()
            self._pause_event = threading.Event()
            self._pause_event.set()
            self.status = "running"
            self._start_wall = time.monotonic()
            gen = self._generation
            t = threading.Thread(
                target=self._run_loop,
                args=(gen, self._stop_event, self._pause_event),
                daemon=True,
                name=f"paysim-replay-{gen}",
            )
            self._worker = t

        self._join_old(old_worker)
        t.start()
        return self.get_state()

    def _resume_locked(self) -> None:
        if self._pause_started is not None:
            self._paused_accum += time.monotonic() - self._pause_started
            self._pause_started = None
        self._pause_event.set()
        self.status = "running"

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self.status == "running":
                self._pause_event.clear()
                self._pause_started = time.monotonic()
                self.status = "paused"
            return self.get_state_locked()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self.status == "paused":
                self._resume_locked()
            return self.get_state_locked()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            old_worker = self._stop_worker_locked()
            if self.status in ("running", "paused"):
                self.status = "stopped"
                self._pause_started = None
        self._join_old(old_worker)
        return self.get_state()

    def restart(self, speed_tps: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            chosen_speed = int(speed_tps) if speed_tps in ALLOWED_SPEEDS else self.target_tps
            old_worker = self._stop_worker_locked()
            self.status = "idle"
        self._join_old(old_worker)
        return self.start(speed_tps=chosen_speed)

    def set_speed(self, speed_tps: int) -> Dict[str, Any]:
        if speed_tps not in ALLOWED_SPEEDS:
            raise ValueError(f"Unsupported speed {speed_tps}. Allowed: {ALLOWED_SPEEDS}")
        with self._lock:
            self.target_tps = speed_tps
            return self.get_state_locked()

    def _run_loop(
        self,
        gen: int,
        stop_event: threading.Event,
        pause_event: threading.Event,
    ) -> None:
        try:
            with self.csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                seq = 0
                last_tick_time = time.monotonic()
                last_tick_processed = 0

                while not stop_event.is_set():
                    if not pause_event.is_set():
                        time.sleep(0.1)
                        last_tick_time = time.monotonic()
                        continue

                    with self._lock:
                        if gen != self._generation:
                            return
                        tps = self.target_tps

                    # Adaptive small batch size to keep UI responsive & CPU light
                    batch_size = max(1, min(25, tps // 5 if tps >= 10 else 1))
                    raw_features: List[Dict[str, Any]] = []
                    actual_labels: List[Optional[int]] = []

                    for _ in range(batch_size):
                        row = next(reader, None)
                        if row is None:
                            break
                        # STRICT GROUND-TRUTH ISOLATION:
                        # Strip isFraud before building feature dict for the model.
                        raw_lbl = row.get("isFraud")
                        actual_labels.append(int(raw_lbl) if raw_lbl in ("0", "1") else None)
                        raw_features.append(
                            {col: row[col] for col in RAW_REQUIRED_COLUMNS}
                        )

                    if not raw_features:
                        with self._lock:
                            if gen == self._generation:
                                self.status = "completed"
                        return

                    batch_t0 = time.monotonic()
                    df = pd.DataFrame(raw_features)
                    for c in RAW_REQUIRED_COLUMNS:
                        if c != "type":
                            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
                    df["step"] = df["step"].astype(int)

                    scored = self.service.predict_batch(df)

                    now_wall = time.monotonic()
                    with self._lock:
                        if gen != self._generation:
                            return
                        for i in range(len(scored)):
                            seq += 1
                            r = scored.iloc[i]
                            tx_id = f"RPL-{seq:06d}"
                            risk_lvl = str(r["risk_level"])
                            risk_cls = (
                                "high"
                                if risk_lvl == "High Risk"
                                else ("medium" if risk_lvl == "Medium Risk" else "low")
                            )
                            is_pred = int(r["is_fraud_pred"])
                            act = actual_labels[i]
                            tx_type = str(r["type"])
                            amt = float(r["amount"])

                            record = {
                                "tx_id": tx_id,
                                "source": "Live Replay",
                                "step": int(r["step"]),
                                "type": tx_type,
                                "amount": round(amt, 2),
                                "oldbalanceOrg": round(float(r["oldbalanceOrg"]), 2),
                                "newbalanceOrig": round(float(r["newbalanceOrig"]), 2),
                                "oldbalanceDest": round(float(r["oldbalanceDest"]), 2),
                                "newbalanceDest": round(float(r["newbalanceDest"]), 2),
                                "fraud_probability_pct": round(float(r["fraud_probability_pct"]), 2),
                                "prediction_label": str(r["prediction_label"]),
                                "risk_level": risk_lvl,
                                "risk_class": risk_cls,
                                "is_fraud_pred": is_pred,
                                "anomaly_percentile": round(float(r["anomaly_percentile"]), 1),
                                # Stored separately for post-prediction eval display only
                                "actual_label": act,
                            }

                            self.processed += 1
                            self.last_step = record["step"]
                            self.type_counts[tx_type] += 1
                            self._amount_sum += amt
                            self._amount_sq_sum += amt * amt

                            if risk_cls == "high":
                                self.high_risk_count += 1
                                self.flagged_count += 1
                                self.type_flagged[tx_type] += 1
                                self.alerts.appendleft(record)
                            elif risk_cls == "medium":
                                self.medium_risk_count += 1
                                self.flagged_count += 1
                                self.type_flagged[tx_type] += 1
                                self.alerts.appendleft(record)
                            else:
                                self.low_risk_count += 1

                            if act is not None:
                                self.eval_available = True
                                if act == 1 and is_pred == 1:
                                    self.eval_tp += 1
                                elif act == 0 and is_pred == 1:
                                    self.eval_fp += 1
                                elif act == 0 and is_pred == 0:
                                    self.eval_tn += 1
                                else:
                                    self.eval_fn += 1

                            self.recent_txs.appendleft(record)
                            if len(self.tx_index_order) >= self.tx_index_order.maxlen:
                                old_id = self.tx_index_order.popleft()
                                self.tx_index.pop(old_id, None)
                            self.tx_index_order.append(tx_id)
                            self.tx_index[tx_id] = record

                        # Record throughput sample once per second
                        dt_tick = now_wall - last_tick_time
                        if dt_tick >= 1.0:
                            delta_n = self.processed - last_tick_processed
                            self.actual_tps = round(delta_n / dt_tick, 1)
                            self.throughput_series.append(
                                {
                                    "t": round(self._elapsed_locked(), 1),
                                    "tps": self.actual_tps,
                                    "flagged": self.flagged_count,
                                }
                            )
                            last_tick_time = now_wall
                            last_tick_processed = self.processed

                    # Pace batch to match target_tps
                    target_dt = len(raw_features) / max(tps, 1)
                    elapsed_batch = time.monotonic() - batch_t0
                    sleep_for = target_dt - elapsed_batch
                    if sleep_for > 0:
                        stop_event.wait(timeout=min(sleep_for, 1.0))

        except Exception as exc:
            with self._lock:
                if gen == self._generation:
                    self.status = "error"
                    self.error_message = str(exc)

    def get_transaction(self, tx_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self.tx_index[tx_id]) if tx_id in self.tx_index else None

    def get_alerts(self, risk_class: str = "", tx_type: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self.alerts)
        if risk_class in ("high", "medium", "low"):
            items = [x for x in items if x["risk_class"] == risk_class]
        if tx_type:
            items = [x for x in items if x["type"] == tx_type.upper()]
        return items[: max(1, min(limit, 300))]

    def get_state_locked(self) -> Dict[str, Any]:
        elapsed = self._elapsed_locked()
        remaining = max(0, self._total_rows - self.processed)
        avg_tps = round(self.processed / elapsed, 1) if elapsed > 0.2 else 0.0
        mean_amt = (self._amount_sum / self.processed) if self.processed > 0 else 0.0
        var_amt = (
            max(0.0, (self._amount_sq_sum / self.processed) - mean_amt * mean_amt)
            if self.processed > 0
            else 0.0
        )
        std_amt = var_amt ** 0.5

        eval_block: Optional[Dict[str, Any]] = None
        if self.eval_available:
            tp, fp, tn, fn = self.eval_tp, self.eval_fp, self.eval_tn, self.eval_fn
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            eval_block = {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "fpr": round(fpr, 4),
                "actual_fraud_seen": tp + fn,
            }

        type_shares = {
            t: round((self.type_counts[t] / self.processed) * 100.0, 2)
            if self.processed > 0
            else 0.0
            for t in VALID_TRANSACTION_TYPES
        }

        return {
            "status": self.status,
            "error_message": self.error_message,
            "dataset_available": self.csv_path.exists(),
            "dataset_name": self.csv_path.name,
            "total_rows": self._total_rows,
            "processed": self.processed,
            "remaining": remaining,
            "progress_pct": round((self.processed / self._total_rows) * 100.0, 2)
            if self._total_rows > 0
            else 0.0,
            "target_tps": self.target_tps,
            "actual_tps": self.actual_tps or avg_tps,
            "avg_tps": avg_tps,
            "elapsed_seconds": round(elapsed, 1),
            "last_step": self.last_step,
            "high_risk_count": self.high_risk_count,
            "medium_risk_count": self.medium_risk_count,
            "low_risk_count": self.low_risk_count,
            "flagged_count": self.flagged_count,
            "type_counts": dict(self.type_counts),
            "type_flagged": dict(self.type_flagged),
            "type_shares": type_shares,
            "amount_mean": round(mean_amt, 2),
            "amount_std": round(std_amt, 2),
            "throughput_series": list(self.throughput_series),
            "recent_transactions": list(self.recent_txs)[:25],
            "recent_alerts": list(self.alerts)[:20],
            "post_prediction_eval": eval_block,
            "allowed_speeds": ALLOWED_SPEEDS,
        }

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return self.get_state_locked()
