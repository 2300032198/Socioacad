import json
import pytest
from fastapi.testclient import TestClient

from src.api.auth import create_access_token
from src.api.main import app


_VALID_PAYLOAD = {
    "id_student": 100501,
    "mean_assessment_score": 55.0,
    "min_assessment_score": 45.0,
    "total_vle_clicks": 480.0,
    "spsvi_score": 0.42,
    "sentiment_trend_slope": -0.05,
    "late_term_spsvi_delta": 0.08,
}


def test_successful_auth_and_invalid_credentials():
    client = TestClient(app)

    r_ok = client.post("/auth/token", json={"username": "test_staff", "password": "StaffPass!123"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["role"] == "academic_staff"
    assert "access_token" in body
    assert "password" not in json.dumps(body).lower()

    r_me = client.get("/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert r_me.status_code == 200
    assert r_me.json() == {"username": "test_staff", "role": "academic_staff"}

    r_bad = client.post("/auth/token", json={"username": "test_staff", "password": "WrongPassword"})
    assert r_bad.status_code == 401


def test_missing_secret_fails_closed(monkeypatch):
    monkeypatch.delenv("SOCIOACAD_JWT_SECRET", raising=False)
    client = TestClient(app)
    r = client.post("/auth/token", json={"username": "test_staff", "password": "StaffPass!123"})
    assert r.status_code == 503
    assert "SOCIOACAD_JWT_SECRET" in r.json()["detail"]


def test_missing_expired_and_invalid_tokens():
    client = TestClient(app)
    protected = [
        ("GET", "/auth/me", None),
        ("POST", "/predict", _VALID_PAYLOAD),
        ("POST", "/predict/batch", {"students": [_VALID_PAYLOAD]}),
        ("POST", "/explain/predict", _VALID_PAYLOAD),
        ("POST", "/risk/assess", _VALID_PAYLOAD),
        ("GET", "/models/metrics", None),
        ("GET", "/fairness/audit", None),
        ("GET", "/interventions", None),
        ("GET", "/alerts", None),
        ("POST", "/alerts/sync", None),
        ("GET", "/alerts/preferences", None),
    ]
    for method, path, body in protected:
        assert client.request(method, path, json=body).status_code == 401

    # Expired token
    expired = create_access_token("test_admin", "admin", expires_seconds=-10)
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401

    # Tampered token
    valid = create_access_token("test_staff", "academic_staff", expires_seconds=3600)
    tampered = valid[:-4] + "AAAA"
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401


def test_rbac_and_privilege_escalation(auth_headers):
    client = TestClient(app)
    res_hdr = auth_headers("researcher")
    staff_hdr = auth_headers("academic_staff", username="test_staff")
    admin_hdr = auth_headers("admin")

    # Researcher can read aggregate metrics & fairness, but CANNOT predict or access interventions/alerts
    assert client.get("/models/comparison", headers=res_hdr).status_code == 200
    assert client.get("/fairness/audit", headers=res_hdr).status_code == 200
    assert client.post("/predict", json=_VALID_PAYLOAD, headers=res_hdr).status_code == 403
    assert client.get("/interventions", headers=res_hdr).status_code == 403
    assert client.get("/alerts", headers=res_hdr).status_code == 403

    # Academic staff can predict & read own preferences, but CANNOT sync cohort alerts (admin-only) or read other advisor prefs
    assert client.post("/predict", json=_VALID_PAYLOAD, headers=staff_hdr).status_code == 200
    assert client.post("/alerts/sync", headers=staff_hdr).status_code == 403
    assert client.get("/alerts/preferences?advisor_id=other_advisor", headers=staff_hdr).status_code == 403
    assert client.get("/alerts/preferences", headers=staff_hdr).status_code == 200

    # Login cannot escalate role by passing extra role field
    r_login = client.post("/auth/token", json={"username": "test_researcher", "password": "ResPass!123", "role": "admin"})
    assert r_login.status_code == 200
    assert r_login.json()["role"] == "researcher"

    # Admin can sync alerts
    assert client.post("/alerts/sync?limit=2", headers=admin_hdr).status_code == 200


def test_cors_size_limits_batch_limits_and_security_headers(auth_headers):
    client = TestClient(app)
    staff_hdr = auth_headers("academic_staff")

    # Allowed CORS origin + security headers
    r_ok = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert r_ok.status_code == 200
    assert r_ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert r_ok.headers.get("x-content-type-options") == "nosniff"
    assert r_ok.headers.get("x-frame-options") == "DENY"
    assert r_ok.headers.get("cache-control") == "no-store"

    # Disallowed CORS origin
    r_bad_origin = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in r_bad_origin.headers

    # Batch > 500 students rejected (422)
    oversized_batch = {"students": [_VALID_PAYLOAD] * 501}
    assert client.post("/predict/batch", json=oversized_batch, headers=staff_hdr).status_code == 422

    # Request > 1MB rejected (413)
    huge_payload = "x" * 1_100_000
    r_413 = client.post("/predict", content=huge_payload, headers={**staff_hdr, "Content-Type": "application/json"})
    assert r_413.status_code == 413
