"""
SQLite persistence for Fraud Investigation Cases & Audit Events.

Thread-safe, parameterized SQL queries, WAL mode for concurrent reads/writes.
Stores analyst workflow status (open, reviewing, confirmed_fraud, false_positive),
notes, and immutable audit history. Never fabricates account relationships.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "investigations.db"

VALID_STATUSES = ["open", "reviewing", "confirmed_fraud", "false_positive"]
STATUS_LABELS = {
    "open": "Open",
    "reviewing": "Reviewing",
    "confirmed_fraud": "Confirmed Fraud",
    "false_positive": "False Positive",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class InvestigationStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS investigation_cases (
                    id TEXT PRIMARY KEY,
                    tx_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    source TEXT NOT NULL DEFAULT 'Single Check',
                    tx_type TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    oldbalanceOrg REAL NOT NULL,
                    newbalanceOrig REAL NOT NULL,
                    oldbalanceDest REAL NOT NULL,
                    newbalanceDest REAL NOT NULL,
                    fraud_probability_pct REAL NOT NULL,
                    prediction_label TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_class TEXT NOT NULL,
                    anomaly_percentile REAL NOT NULL DEFAULT 0.0,
                    actual_label INTEGER,
                    summary_note TEXT DEFAULT ''
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS case_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    FOREIGN KEY (case_id) REFERENCES investigation_cases(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cases_status ON investigation_cases(status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cases_risk ON investigation_cases(risk_class);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_case ON case_events(case_id);"
            )

    def create_case(self, tx: Dict[str, Any], initial_note: str = "") -> Dict[str, Any]:
        case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
        now = _utc_now()
        note = str(initial_note or "").strip()[:1000]
        tx_id = str(tx.get("tx_id") or tx.get("id") or uuid.uuid4().hex[:10].upper())

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO investigation_cases (
                    id, tx_id, created_at, updated_at, status, source,
                    tx_type, step, amount, oldbalanceOrg, newbalanceOrig,
                    oldbalanceDest, newbalanceDest, fraud_probability_pct,
                    prediction_label, risk_level, risk_class, anomaly_percentile,
                    actual_label, summary_note
                ) VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    tx_id,
                    now,
                    now,
                    str(tx.get("source", "Single Check")),
                    str(tx["type"]),
                    int(tx["step"]),
                    float(tx["amount"]),
                    float(tx["oldbalanceOrg"]),
                    float(tx["newbalanceOrig"]),
                    float(tx["oldbalanceDest"]),
                    float(tx["newbalanceDest"]),
                    float(tx["fraud_probability_pct"]),
                    str(tx["prediction_label"]),
                    str(tx["risk_level"]),
                    str(tx["risk_class"]),
                    float(tx.get("anomaly_percentile", 0.0)),
                    int(tx["actual_label"]) if tx.get("actual_label") in (0, 1) else None,
                    note,
                ),
            )
            detail = "Case created from alert queue."
            if note:
                detail = f"Case created. Note: {note}"
            conn.execute(
                "INSERT INTO case_events (case_id, created_at, event_type, detail) VALUES (?, ?, 'created', ?)",
                (case_id, now, detail),
            )
        return self.get_case(case_id)  # type: ignore[return-value]

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM investigation_cases WHERE id = ?", (case_id,)
            ).fetchone()
            if row is None:
                return None
            events = conn.execute(
                "SELECT * FROM case_events WHERE case_id = ? ORDER BY id DESC",
                (case_id,),
            ).fetchall()
            data = dict(row)
            data["status_label"] = STATUS_LABELS.get(data["status"], data["status"])
            data["events"] = [dict(e) for e in events]
            return data

    def find_case_by_tx_id(self, tx_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM investigation_cases WHERE tx_id = ? ORDER BY created_at DESC LIMIT 1",
                (tx_id,),
            ).fetchone()
        if row is None:
            return None
        return self.get_case(row["id"])

    def list_cases(
        self,
        status: str = "",
        risk_class: str = "",
        tx_type: str = "",
        query: str = "",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if status in VALID_STATUSES:
            clauses.append("status = ?")
            params.append(status)
        if risk_class in ("high", "medium", "low"):
            clauses.append("risk_class = ?")
            params.append(risk_class)
        if tx_type:
            clauses.append("tx_type = ?")
            params.append(tx_type.upper())
        if query:
            q = f"%{query.lower()}%"
            clauses.append(
                "(LOWER(id) LIKE ? OR LOWER(tx_id) LIKE ? OR LOWER(tx_type) LIKE ? OR LOWER(summary_note) LIKE ?)"
            )
            params.extend([q, q, q, q])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM investigation_cases {where} ORDER BY updated_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["status_label"] = STATUS_LABELS.get(d["status"], d["status"])
            out.append(d)
        return out

    def update_status(self, case_id: str, new_status: str, note: str = "") -> Optional[Dict[str, Any]]:
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status {new_status!r}. Allowed: {VALID_STATUSES}")
        now = _utc_now()
        clean_note = str(note or "").strip()[:1000]
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "SELECT status FROM investigation_cases WHERE id = ?", (case_id,)
            ).fetchone()
            if cur is None:
                return None
            old_status = cur["status"]
            conn.execute(
                "UPDATE investigation_cases SET status = ?, updated_at = ? WHERE id = ?",
                (new_status, now, case_id),
            )
            detail = f"Status changed: {STATUS_LABELS.get(old_status, old_status)} → {STATUS_LABELS.get(new_status, new_status)}"
            if clean_note:
                detail += f" | Note: {clean_note}"
            conn.execute(
                "INSERT INTO case_events (case_id, created_at, event_type, detail) VALUES (?, ?, 'status_change', ?)",
                (case_id, now, detail),
            )
        return self.get_case(case_id)

    def add_note(self, case_id: str, note: str) -> Optional[Dict[str, Any]]:
        clean_note = str(note or "").strip()[:1000]
        if not clean_note:
            raise ValueError("Note cannot be empty.")
        now = _utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "SELECT id FROM investigation_cases WHERE id = ?", (case_id,)
            ).fetchone()
            if cur is None:
                return None
            conn.execute(
                "UPDATE investigation_cases SET summary_note = ?, updated_at = ? WHERE id = ?",
                (clean_note, now, case_id),
            )
            conn.execute(
                "INSERT INTO case_events (case_id, created_at, event_type, detail) VALUES (?, ?, 'note', ?)",
                (case_id, now, clean_note),
            )
        return self.get_case(case_id)

    def summary_counts(self) -> Dict[str, int]:
        counts = {s: 0 for s in VALID_STATUSES}
        counts["total"] = 0
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM investigation_cases GROUP BY status"
            ).fetchall()
        for r in rows:
            st = str(r["status"])
            c = int(r["cnt"])
            counts[st] = c
            counts["total"] += c
        return counts
