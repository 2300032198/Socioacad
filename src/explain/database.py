import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class SupportDatabase:
    """SQLite persistence for teacher interventions, risk alerts, and notification preferences."""

    def __init__(self, db_path: str = "data/socioacad_support.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interventions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    id_student INTEGER NOT NULL,
                    teacher_name TEXT NOT NULL,
                    intervention_note TEXT NOT NULL,
                    recommended_actions TEXT NOT NULL,
                    follow_up_date TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Open',
                    baseline_score REAL,
                    baseline_risk_prob REAL,
                    followup_score REAL,
                    followup_risk_prob REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    id_student INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    risk_probability REAL NOT NULL,
                    indicators_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'New',
                    acknowledged_by TEXT,
                    resolution_note TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notification_preferences (
                    advisor_id TEXT PRIMARY KEY,
                    email_enabled INTEGER NOT NULL DEFAULT 1,
                    min_severity TEXT NOT NULL DEFAULT 'HIGH',
                    digest_frequency TEXT NOT NULL DEFAULT 'daily',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Interventions
    # ------------------------------------------------------------------
    def create_intervention(
        self,
        id_student: int,
        teacher_name: str,
        intervention_note: str,
        recommended_actions: str,
        follow_up_date: str,
        baseline_score: Optional[float] = None,
        baseline_risk_prob: Optional[float] = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO interventions (
                    id_student, teacher_name, intervention_note, recommended_actions,
                    follow_up_date, status, baseline_score, baseline_risk_prob,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'Open', ?, ?, ?, ?)
                """,
                (
                    int(id_student),
                    teacher_name,
                    intervention_note,
                    recommended_actions,
                    follow_up_date,
                    baseline_score,
                    baseline_risk_prob,
                    now,
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_intervention_progress(
        self,
        intervention_id: int,
        status: Optional[str] = None,
        followup_score: Optional[float] = None,
        followup_risk_prob: Optional[float] = None,
        intervention_note: Optional[str] = None,
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        fields = ["updated_at = ?"]
        vals: List[Any] = [now]
        if status is not None:
            fields.append("status = ?")
            vals.append(status)
        if followup_score is not None:
            fields.append("followup_score = ?")
            vals.append(float(followup_score))
        if followup_risk_prob is not None:
            fields.append("followup_risk_prob = ?")
            vals.append(float(followup_risk_prob))
        if intervention_note is not None:
            fields.append("intervention_note = ?")
            vals.append(intervention_note)
        vals.append(int(intervention_id))
        with self._connect() as conn:
            cur = conn.execute(f"UPDATE interventions SET {', '.join(fields)} WHERE id = ?", vals)
            conn.commit()
            return cur.rowcount > 0

    def list_interventions(self, id_student: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if id_student is not None:
                rows = conn.execute(
                    "SELECT * FROM interventions WHERE id_student = ? ORDER BY id DESC", (int(id_student),)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM interventions ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------
    def create_alert(
        self,
        id_student: int,
        severity: str,
        risk_probability: float,
        indicators: List[Dict[str, Any]],
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    id_student, severity, risk_probability, indicators_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'New', ?, ?)
                """,
                (int(id_student), severity, float(risk_probability), json.dumps(indicators), now, now),
            )
            conn.commit()
            return int(cur.lastrowid)

    def update_alert_status(
        self,
        alert_id: int,
        status: str,
        acknowledged_by: Optional[str] = None,
        resolution_note: Optional[str] = None,
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE alerts
                SET status = ?, acknowledged_by = COALESCE(?, acknowledged_by),
                    resolution_note = COALESCE(?, resolution_note), updated_at = ?
                WHERE id = ?
                """,
                (status, acknowledged_by, resolution_note, now, int(alert_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def list_alerts(self, status: Optional[str] = None, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        query = "SELECT * FROM alerts WHERE 1=1"
        params: List[Any] = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if severity:
            query += " AND severity = ?"
            params.append(severity)
        query += " ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["indicators"] = json.loads(d.pop("indicators_json", "[]"))
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # Notification Preferences
    # ------------------------------------------------------------------
    def get_preferences(self, advisor_id: str = "default_advisor") -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM notification_preferences WHERE advisor_id = ?", (advisor_id,)
            ).fetchone()
            if row:
                d = dict(row)
                d["email_enabled"] = bool(d["email_enabled"])
                return d
            return {
                "advisor_id": advisor_id,
                "email_enabled": True,
                "min_severity": "HIGH",
                "digest_frequency": "daily",
                "updated_at": None,
            }

    def save_preferences(
        self,
        advisor_id: str = "default_advisor",
        email_enabled: bool = True,
        min_severity: str = "HIGH",
        digest_frequency: str = "daily",
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO notification_preferences (advisor_id, email_enabled, min_severity, digest_frequency, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(advisor_id) DO UPDATE SET
                    email_enabled = excluded.email_enabled,
                    min_severity = excluded.min_severity,
                    digest_frequency = excluded.digest_frequency,
                    updated_at = excluded.updated_at
                """,
                (advisor_id, int(email_enabled), min_severity, digest_frequency, now),
            )
            conn.commit()
        return self.get_preferences(advisor_id)
