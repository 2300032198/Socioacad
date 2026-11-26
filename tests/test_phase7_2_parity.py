import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from src.api.main import app
from src.features.preprocessor import engineer_multimodal_features
from src.utils.metrics import compute_classification_metrics
from src.utils.model_registry import load_production_bundle


def test_training_serving_engineered_feature_and_holdout_parity():
    """1 & 7. Identical raw inputs through training and serving paths produce exact manifest parity."""
    bundle = load_production_bundle("v1.1.0")
    master = pd.read_csv("data/processed/master_student_features.csv").drop(
        columns=["latent_risk", "socioacad_risk_prob"], errors="ignore"
    )
    weekly_df = pd.read_csv("data/processed/weekly_student_sequences.csv")
    posts_df = pd.read_csv("data/synthetic/student_social_posts.csv")

    enriched = engineer_multimodal_features(master, weekly_df=weekly_df, posts_df=posts_df, strict=True)
    y_all = enriched["is_at_risk"].astype(int).values
    _, test_idx = train_test_split(np.arange(len(enriched)), test_size=0.20, random_state=42, stratify=y_all)

    test_df = enriched.iloc[test_idx]
    X_test = bundle["pipeline"].transform(test_df)
    raw_p = bundle["model"].predict_proba(X_test)[:, 1]
    cal_p = bundle["calibrator"].predict_proba(raw_p.reshape(-1, 1))[:, 1]
    preds = (cal_p >= bundle["threshold"]).astype(int)

    met = compute_classification_metrics(test_df["is_at_risk"].astype(int).values, preds, cal_p)
    expected = bundle["manifest"]["holdout_metrics"]

    assert met["accuracy"] == pytest.approx(expected["accuracy"], abs=1e-9)
    assert met["f1_at_risk"] == pytest.approx(expected["f1_at_risk"], abs=1e-9)
    assert met["confusion_matrix"] == expected["confusion_matrix"]


def test_missing_social_post_input_rejected_strictly(auth_headers):
    """2 & 4. Missing social-post input or missing required features are rejected, never zero-filled."""
    df = pd.DataFrame([{
        "id_student": 100001,
        "mean_assessment_score": 60.0,
        "min_assessment_score": 50.0,
        "total_vle_clicks": 500.0,
        "spsvi_score": 0.40,
        "late_term_spsvi_delta": 0.05,
    }])
    with pytest.raises(ValueError, match="sentiment_trend_slope"):
        engineer_multimodal_features(df, weekly_df=None, posts_df=None, strict=True)

    client = TestClient(app)
    incomplete_payload = {
        "id_student": 100001,
        "mean_assessment_score": 60.0,
        "min_assessment_score": 50.0,
        "total_vle_clicks": 500.0,
        "spsvi_score": 0.40,
    }
    r = client.post("/predict", json=incomplete_payload, headers=auth_headers("academic_staff"))
    assert r.status_code == 422
    assert "sentiment_trend_slope" in r.json()["detail"] or "late_term_spsvi_delta" in r.json()["detail"]


def test_valid_social_post_input_parity_between_raw_posts_and_derived_slope(auth_headers):
    """3, 5, 6 & 8. Supplying raw social_posts + weekly_records matches pre-computed derived slopes."""
    client = TestClient(app)
    hdrs = auth_headers("academic_staff")

    posts = [
        {"week": 1, "sentiment_polarity": 0.6},
        {"week": 2, "sentiment_polarity": 0.4},
        {"week": 3, "sentiment_polarity": 0.2},
    ]
    # Linear slope over weeks [1,2,3] with polarity [0.6, 0.4, 0.2] is -0.20
    weeks = [
        {"week": 1, "vle_clicks": 70.0, "spsvi_weekly": 0.20},
        {"week": 10, "vle_clicks": 30.0, "spsvi_weekly": 0.50},
    ]
    # late_term_spsvi_delta = 0.50 - 0.20 = +0.30

    base = {
        "id_student": 777001,
        "mean_assessment_score": 55.0,
        "min_assessment_score": 45.0,
        "total_vle_clicks": 480.0,
        "spsvi_score": 0.42,
    }
    payload_raw = {**base, "social_posts": posts, "weekly_records": weeks}
    payload_derived = {**base, "sentiment_trend_slope": -0.20, "late_term_spsvi_delta": 0.30}

    r_raw = client.post("/predict", json=payload_raw, headers=hdrs)
    r_der = client.post("/predict", json=payload_derived, headers=hdrs)
    assert r_raw.status_code == 200
    assert r_der.status_code == 200
    assert r_raw.json()["risk_probability"] == pytest.approx(r_der.json()["risk_probability"], abs=1e-6)
    assert r_raw.json()["risk_tier"] == r_der.json()["risk_tier"]

    # Batch parity
    r_batch = client.post("/predict/batch", json={"students": [payload_raw, payload_derived]}, headers=hdrs)
    assert r_batch.status_code == 200
    preds = r_batch.json()["predictions"]
    assert preds[0]["risk_probability"] == pytest.approx(preds[1]["risk_probability"], abs=1e-6)

    # Explanation & risk assessment workflows
    assert client.post("/explain/predict", json=payload_raw, headers=hdrs).status_code == 200
    assert client.post("/risk/assess", json=payload_raw, headers=hdrs).status_code == 200
