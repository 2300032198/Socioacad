import io
import json
import os
import time

import openpyxl
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.api.auth import AuthenticatedUser, create_access_token, hash_password
from src.dashboard.data_service import (
    generate_csv_bytes,
    generate_excel_bytes,
    generate_pdf_bytes,
    load_all_datasets,
)
from src.dashboard.sections import (
    render_data_management,
    render_model_laboratory,
    render_settings,
    render_students,
)
from src.dashboard.security import (
    ALL_NAVIGATION_ITEMS,
    authenticate_dashboard_user,
    authorize_section,
    filter_authorized_students,
    get_allowed_sections,
    resolve_authorized_advisor_id,
    validate_session_token,
)
from src.explain.database import SupportDatabase


def _login_app(username: str, password: str) -> AppTest:
    at = AppTest.from_file("src/dashboard/app.py", default_timeout=30)
    at.run()
    assert not at.exception
    at.text_input[0].set_value(username)
    at.text_input[1].set_value(password)
    at.button[0].click().run()
    assert not at.exception
    return at


def test_unauthenticated_and_missing_config_fail_closed(monkeypatch):
    # Unauthenticated sees login gate and zero navigation radios
    at = AppTest.from_file("src/dashboard/app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio) == 0

    # Missing secret fails closed
    monkeypatch.delenv("SOCIOACAD_JWT_SECRET", raising=False)
    at_missing = AppTest.from_file("src/dashboard/app.py", default_timeout=30)
    at_missing.run()
    assert not at_missing.exception
    assert len(at_missing.error) >= 1
    assert len(at_missing.sidebar.radio) == 0


def test_invalid_login_session_expiration_and_logout():
    # Invalid password rejected
    at = _login_app("test_staff", "WrongPassword!")
    assert len(at.error) >= 1
    assert len(at.sidebar.radio) == 0

    # Valid login succeeds
    at = _login_app("test_staff", "StaffPass!123")
    assert len(at.sidebar.radio) == 1

    # Expired token invalidates session
    expired_tok = create_access_token("test_staff", "academic_staff", expires_seconds=-5)
    assert validate_session_token(expired_tok) is None
    assert validate_session_token("tampered.token.value") is None

    # Logout clears session and returns to login gate
    logout_btn = [b for b in at.sidebar.button if b.label == "Logout"][0]
    logout_btn.click().run()
    assert not at.exception
    assert len(at.sidebar.radio) == 0


def test_role_based_section_access_and_direct_url_blocking():
    admin_sections = get_allowed_sections("admin")
    staff_sections = get_allowed_sections("academic_staff")
    researcher_sections = get_allowed_sections("researcher")

    assert len(admin_sections) == 13
    assert "12. Data Management" not in staff_sections
    assert "13. Settings" not in staff_sections
    assert set(researcher_sections) == {
        "1. Overview Dashboard",
        "8. Academic Analytics",
        "9. Model Laboratory",
        "10. Model Explainability",
        "11. Reports",
    }

    # UI navigation reflects role
    at_res = _login_app("test_researcher", "ResPass!123")
    assert at_res.sidebar.radio[0].options == researcher_sections

    # Direct URL query parameter bypass attempt blocked for researcher -> 2. Students
    at_res.query_params["page"] = "2. Students"
    at_res.run()
    assert not at_res.exception
    assert any("Access Denied" in e.value for e in at_res.error)

    # Direct renderer invocation enforces server-side authorization
    researcher = AuthenticatedUser(username="test_researcher", role="researcher")
    staff = AuthenticatedUser(username="test_staff", role="academic_staff")
    admin = AuthenticatedUser(username="test_admin", role="admin")

    data = load_all_datasets()
    with pytest.raises(PermissionError):
        render_students(data, None, 0.5, current_user=researcher)
    with pytest.raises(PermissionError):
        render_data_management(data, None, current_user=staff)
    with pytest.raises(PermissionError):
        render_settings(None, current_user=staff)
    # Allowed section succeeds
    authorize_section(researcher, "9. Model Laboratory")
    authorize_section(admin, "13. Settings")
    render_model_laboratory(data, current_user=researcher)


def test_advisor_and_student_data_isolation(monkeypatch):
    users = {
        "advisor_a": {
            "password_hash": hash_password("AdvisorAPass1!"),
            "role": "academic_staff",
            "advisor_id": "advisor_a",
            "assigned_students": [101, 102],
        },
        "advisor_b": {
            "password_hash": hash_password("AdvisorBPass1!"),
            "role": "academic_staff",
            "advisor_id": "advisor_b",
            "assigned_students": [201],
        },
        "researcher_u": {
            "password_hash": hash_password("ResearchPass1!"),
            "role": "researcher",
        },
        "admin_u": {
            "password_hash": hash_password("AdminPass123!"),
            "role": "admin",
        },
    }
    monkeypatch.setenv("SOCIOACAD_USERS_JSON", json.dumps(users))

    df = pd.DataFrame([
        {"id_student": 101, "advisor_id": "advisor_a", "mean_assessment_score": 80.0},
        {"id_student": 102, "advisor_id": "advisor_a", "mean_assessment_score": 65.0},
        {"id_student": 201, "advisor_id": "advisor_b", "mean_assessment_score": 45.0},
    ])

    adv_a = AuthenticatedUser(username="advisor_a", role="academic_staff")
    admin_u = AuthenticatedUser(username="admin_u", role="admin")
    res_u = AuthenticatedUser(username="researcher_u", role="researcher")

    scoped_a = filter_authorized_students(df, adv_a)
    assert scoped_a["id_student"].tolist() == [101, 102]
    assert len(filter_authorized_students(df, admin_u)) == 3
    with pytest.raises(PermissionError):
        filter_authorized_students(df, res_u)

    assert resolve_authorized_advisor_id(adv_a) == "advisor_a"
    with pytest.raises(PermissionError):
        resolve_authorized_advisor_id(adv_a, requested_advisor_id="advisor_b")
    assert resolve_authorized_advisor_id(admin_u, requested_advisor_id="advisor_b") == "advisor_b"


def test_sqlite_authorization_and_audit_logging(tmp_path):
    db = SupportDatabase(db_path=str(tmp_path / "test_sec.db"))
    admin = AuthenticatedUser(username="admin_user", role="admin")
    staff_a = AuthenticatedUser(username="staff_a", role="academic_staff")
    researcher = AuthenticatedUser(username="researcher_user", role="researcher")

    # Researcher denied all writes and preference reads
    with pytest.raises(PermissionError):
        db.create_intervention(101, "Dr. R", "Note", "Action", "2026-12-01", actor=researcher)
    with pytest.raises(PermissionError):
        db.create_alert(101, "HIGH", 0.8, [], actor=researcher)
    with pytest.raises(PermissionError):
        db.get_preferences("staff_a", actor=researcher)

    # Academic staff denied cohort alert sync and cross-advisor preferences
    with pytest.raises(PermissionError):
        db.create_alert(101, "HIGH", 0.8, [], actor=staff_a, sync_mode=True)
    with pytest.raises(PermissionError):
        db.save_preferences("staff_b", True, "HIGH", "daily", actor=staff_a)

    # Authorized writes succeed and create audit logs
    int_id = db.create_intervention(101, "Staff A", "Follow up", "Study plan", "2026-12-01", actor=staff_a)
    assert int_id > 0
    prefs = db.save_preferences("staff_a", False, "CRITICAL", "weekly", actor=staff_a)
    assert prefs["advisor_id"] == "staff_a"

    alert_id = db.create_alert(101, "CRITICAL", 0.9, [], actor=admin, sync_mode=True)
    assert alert_id > 0

    logs = db.list_audit_logs(actor=admin)
    assert any(l["outcome"] == "DENIED" and l["actor_username"] == "researcher_user" for l in logs)
    assert any(l["outcome"] == "SUCCESS" and l["action"] == "create_intervention" for l in logs)

    with pytest.raises(PermissionError):
        db.list_audit_logs(actor=staff_a)


def test_export_permissions_and_formula_injection_protection():
    admin = AuthenticatedUser(username="admin_user", role="admin")
    staff = AuthenticatedUser(username="staff_user", role="academic_staff")
    researcher = AuthenticatedUser(username="researcher_user", role="researcher")

    malicious_df = pd.DataFrame([
        {
            "id_student": 1001,
            "note": "=CMD|'/C calc'!A0",
            "plus": "+1+1",
            "minus_text": "-2+3",
            "at_text": "@SUM(1+1)",
            "tab_text": "\t=1+1",
            "neg_num": -12.5,
            "neg_int": -3,
        }
    ])

    # Unauthenticated & researcher blocked from PII exports
    with pytest.raises(PermissionError):
        generate_csv_bytes(malicious_df, user=None, contains_student_pii=True)
    with pytest.raises(PermissionError):
        generate_csv_bytes(malicious_df, user=researcher, contains_student_pii=True)
    with pytest.raises(PermissionError):
        generate_excel_bytes({"Students": malicious_df}, user=researcher, contains_student_pii=True)
    with pytest.raises(PermissionError):
        generate_pdf_bytes("Student Report", "Sub", [("S1", ["line"])], user=researcher, contains_student_pii=True)

    # Researcher allowed aggregate model evaluation PDF/Excel
    agg_pdf = generate_pdf_bytes("Model Eval", "Sub", [("Summary", ["Acc=0.88"])], user=researcher, contains_student_pii=False)
    assert agg_pdf[:4] == b"%PDF"

    # CSV formula injection neutralized while negative numbers preserved
    csv_text = generate_csv_bytes(malicious_df, user=staff, contains_student_pii=True).decode("utf-8")
    parsed_csv = pd.read_csv(io.StringIO(csv_text))
    assert parsed_csv.loc[0, "note"].startswith("'=CMD")
    assert parsed_csv.loc[0, "plus"].startswith("'+1+1")
    assert parsed_csv.loc[0, "minus_text"].startswith("'-2+3")
    assert parsed_csv.loc[0, "at_text"].startswith("'@SUM")
    assert parsed_csv.loc[0, "tab_text"].startswith("'\t=1+1")
    assert float(parsed_csv.loc[0, "neg_num"]) == -12.5
    assert int(parsed_csv.loc[0, "neg_int"]) == -3

    # Excel formula injection neutralized while negative numbers preserved
    xls_bytes = generate_excel_bytes({"Students": malicious_df}, user=admin, contains_student_pii=True)
    wb = openpyxl.load_workbook(io.BytesIO(xls_bytes))
    ws = wb["Students"]
    headers = [cell.value for cell in ws[1]]
    row = {h: ws.cell(row=2, column=idx + 1).value for idx, h in enumerate(headers)}
    assert str(row["note"]).startswith("'=CMD")
    assert str(row["plus"]).startswith("'+1+1")
    assert str(row["minus_text"]).startswith("'-2+3")
    assert str(row["at_text"]).startswith("'@SUM")
    assert float(row["neg_num"]) == -12.5
    assert int(row["neg_int"]) == -3
