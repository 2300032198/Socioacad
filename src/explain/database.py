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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    actor_username TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    outcome TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _record_audit(
        self,
        conn: sqlite3.Connection,
        actor: Optional[Any],
        action: str,
        target_type: str,
        target_id: Any,
        outcome: str = "SUCCESS",
    ) -> None:
        if actor is None:
            return
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO audit_log (timestamp, actor_username, actor_role, action, target_type, target_id, outcome)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                str(getattr(actor, "username", "unknown")),
                str(getattr(actor, "role", "unknown")),
                action,
                target_type,
                str(target_id),
                outcome,
            ),
        )

    def _authorize_actor(
        self,
        actor: Optional[Any],
        allowed_roles: set,
        action: str,
        target_type: str,
        target_id: Any = "-",
        advisor_id: Optional[str] = None,
    ) -> None:
        if actor is None:
            return
        role = getattr(actor, "role", None)
        username = str(getattr(actor, "username", "unknown"))
        if role not in allowed_roles:
            with self._connect() as conn:
                self._record_audit(conn, actor, action, target_type, target_id, outcome="DENIED")
                conn.commit()
            raise PermissionError(f"Role '{role}' is not authorized to perform '{action}'.")
        if advisor_id is not None and role == "academic_staff" and advisor_id != username:
            with self._connect() as conn:
                self._record_audit(conn, actor, action, target_type, advisor_id, outcome="DENIED")
                conn.commit()
            raise PermissionError("Academic staff cannot access or modify another advisor's preferences.")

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
        actor: Optional[Any] = None,
    ) -> int:
        self._authorize_actor(actor, {"admin", "academic_staff"}, "create_intervention", "intervention", id_student)
        if not str(teacher_name).strip() or not str(intervention_note).strip():
            raise ValueError("teacher_name and intervention_note must be non-empty.")
        if baseline_risk_prob is not None and not (0.0 <= float(baseline_risk_prob) <= 1.0):
            raise ValueError("baseline_risk_prob must be between 0 and 1.")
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
                    teacher_name.strip(),
                    intervention_note.strip(),
                    recommended_actions,
                    follow_up_date,
                    baseline_score,
                    baseline_risk_prob,
                    now,
                    now,
                ),
            )
            self._record_audit(conn, actor, "create_intervention", "intervention", cur.lastrowid)
            conn.commit()
            return int(cur.lastrowid)

    def update_intervention_progress(
        self,
        intervention_id: int,
        status: Optional[str] = None,
        followup_score: Optional[float] = None,
        followup_risk_prob: Optional[float] = None,
        intervention_note: Optional[str] = None,
        actor: Optional[Any] = None,
    ) -> bool:
        self._authorize_actor(actor, {"admin", "academic_staff"}, "update_intervention", "intervention", intervention_id)
        if followup_score is not None and not (0.0 <= float(followup_score) <= 100.0):
            raise ValueError("followup_score must be between 0 and 100.")
        if followup_risk_prob is not None and not (0.0 <= float(followup_risk_prob) <= 1.0):
            raise ValueError("followup_risk_prob must be between 0 and 1.")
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
            self._record_audit(conn, actor, "update_intervention", "intervention", intervention_id)
            conn.commit()
            return cur.rowcount > 0

    def list_interventions(self, id_student: Optional[int] = None, actor: Optional[Any] = None) -> List[Dict[str, Any]]:
        self._authorize_actor(actor, {"admin", "academic_staff"}, "list_interventions", "intervention", id_student or "all")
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
        actor: Optional[Any] = None,
        sync_mode: bool = False,
    ) -> int:
        allowed = {"admin"} if sync_mode else {"admin", "academic_staff"}
        self._authorize_actor(actor, allowed, "create_alert", "alert", id_student)
        if not (0.0 <= float(risk_probability) <= 1.0):
            raise ValueError("risk_probability must be between 0 and 1.")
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
            self._record_audit(conn, actor, "create_alert", "alert", cur.lastrowid)
            conn.commit()
            return int(cur.lastrowid)

    def update_alert_status(
        self,
        alert_id: int,
        status: str,
        acknowledged_by: Optional[str] = None,
        resolution_note: Optional[str] = None,
        actor: Optional[Any] = None,
    ) -> bool:
        self._authorize_actor(actor, {"admin", "academic_staff"}, "update_alert", "alert", alert_id)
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
            self._record_audit(conn, actor, "update_alert", "alert", alert_id)
            conn.commit()
            return cur.rowcount > 0

    def list_alerts(
        self,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        actor: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        self._authorize_actor(actor, {"admin", "academic_staff"}, "list_alerts", "alert", "all")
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
    def get_preferences(self, advisor_id: str = "default_advisor", actor: Optional[Any] = None) -> Dict[str, Any]:
        self._authorize_actor(
            actor,
            {"admin", "academic_staff"},
            "get_preferences",
            "preferences",
            advisor_id,
            advisor_id=advisor_id,
        )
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
        actor: Optional[Any] = None,
    ) -> Dict[str, Any]:
        self._authorize_actor(
            actor,
            {"admin", "academic_staff"},
            "save_preferences",
            "preferences",
            advisor_id,
            advisor_id=advisor_id,
        )
        if not str(advisor_id).strip():
            raise ValueError("advisor_id must be non-empty.")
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
            self._record_audit(conn, actor, "save_preferences", "preferences", advisor_id)
            conn.commit()
        return self.get_preferences(advisor_id, actor=actor)

    def list_audit_logs(self, limit: int = 50, actor: Optional[Any] = None) -> List[Dict[str, Any]]:
        self._authorize_actor(actor, {"admin"}, "list_audit_logs", "audit_log", "all")
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return [dict(r) for r in rows]
