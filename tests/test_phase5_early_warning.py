import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.explain.database import SupportDatabase
from src.explain.risk_engine import (
    classify_risk_tier,
    compute_prediction_uncertainty,
    compute_validated_thresholds,
    detect_warning_indicators,
    evaluate_subgroup_fairness,
    generate_evidence_recommendations,
)


def test_validated_thresholds_and_uncertainty():
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    y_prob = np.array([0.08, 0.12, 0.25, 0.35, 0.58, 0.82, 0.20, 0.91])
    thresh = compute_validated_thresholds(y_true, y_prob, base_tau=0.27)
    assert thresh["low_max"] < thresh["moderate_max"] < thresh["high_max"]

    assert classify_risk_tier(0.10, thresh) == "LOW"
    assert classify_risk_tier(0.30, thresh) == "MODERATE"
    assert classify_risk_tier(0.95, thresh) == "CRITICAL"

    unc = compute_prediction_uncertainty(0.28, threshold=0.27)
    assert unc["binary_entropy"] > 0.0
    assert "High Uncertainty" in unc["uncertainty_level"]


def test_warning_indicators_and_evidence_recommendations():
    student = {
        "code_module": "CCC",
        "mean_assessment_score": 42.0,
        "min_assessment_score": 30.0,
        "score_trend_slope": -2.5,
        "score_drop_w4_to_w12": -15.0,
        "total_vle_clicks": 350.0,
        "vle_zero_activity_weeks": 3,
        "vle_decay_ratio": 0.50,
        "vle_clicks_slope": -2.0,
        "spsvi_score": 0.52,
        "vle_late_night_fraction": 0.35,
        "avg_response_latency_hrs": 20.0,
    }
    inds = detect_warning_indicators(student)
    assert len(inds) >= 5
    recs = generate_evidence_recommendations(student, inds, "CRITICAL")
    assert len(recs) >= 3
    assert any("CCC" in r["action"] for r in recs)


def test_sqlite_support_database_crud(tmp_path):
    db = SupportDatabase(db_path=str(tmp_path / "test_support.db"))

    int_id = db.create_intervention(
        id_student=100001,
        teacher_name="Prof. Smith",
        intervention_note="Initial outreach",
        recommended_actions="Weekly tutoring",
        follow_up_date="2026-12-05",
        baseline_score=48.0,
        baseline_risk_prob=0.78,
    )
    assert int_id >= 1
    assert db.update_intervention_progress(int_id, status="Completed", followup_score=67.0, followup_risk_prob=0.31)
    items = db.list_interventions(id_student=100001)
    assert len(items) == 1
    assert items[0]["followup_score"] == 67.0

    alert_id = db.create_alert(100001, "CRITICAL", 0.78, [{"indicator": "Poor Assessment Performance"}])
    assert db.update_alert_status(alert_id, "Resolved", acknowledged_by="Advisor A", resolution_note="Done")
    alerts = db.list_alerts(status="Resolved", severity="CRITICAL")
    assert len(alerts) == 1
    assert alerts[0]["resolution_note"] == "Done"

    prefs = db.save_preferences("advisor_1", email_enabled=False, min_severity="CRITICAL", digest_frequency="weekly")
    assert prefs["email_enabled"] is False
    assert prefs["min_severity"] == "CRITICAL"


def test_subgroup_fairness_audit():
    df = pd.DataFrame({
        "gender": ["M", "M", "M", "M", "M", "F", "F", "F", "F", "F"],
        "is_at_risk": [0, 0, 1, 1, 0, 0, 1, 0, 1, 0],
        "predicted_risk_prob": [0.1, 0.2, 0.8, 0.7, 0.3, 0.1, 0.75, 0.2, 0.65, 0.15],
    })
    res = evaluate_subgroup_fairness(df, threshold=0.27, attributes=["gender"])
    assert "gender" in res["subgroups"]
    assert len(res["subgroups"]["gender"]) == 2


def test_phase5_api_endpoints(auth_headers):
    client = TestClient(app)
    hdrs = auth_headers("admin")
    payload = {
        "id_student": 100010,
        "mean_assessment_score": 44.0,
        "min_assessment_score": 31.0,
        "total_vle_clicks": 320.0,
        "spsvi_score": 0.55,
        "sentiment_trend_slope": -0.04,
        "late_term_spsvi_delta": 0.09,
    }
    r = client.post("/risk/assess", json=payload, headers=hdrs)
    assert r.status_code == 200
    body = r.json()
    assert body["risk_tier"] in {"LOW", "MODERATE", "HIGH", "CRITICAL"}
    assert "uncertainty" in body
    assert "warning_indicators" in body
    assert "recommendations" in body

    r_fair = client.get("/fairness/audit", headers=hdrs)
    assert r_fair.status_code == 200
    assert "subgroups" in r_fair.json()

    r_pref = client.get("/alerts/preferences", headers=hdrs)
    assert r_pref.status_code == 200
