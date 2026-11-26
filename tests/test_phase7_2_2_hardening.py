import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.features.preprocessor import engineer_multimodal_features


_BASE = {
    "id_student": 888001,
    "mean_assessment_score": 58.0,
    "min_assessment_score": 44.0,
    "total_vle_clicks": 510.0,
    "spsvi_score": 0.41,
}
_POSTS = [{"week": 1, "sentiment_polarity": 0.5}, {"week": 2, "sentiment_polarity": 0.3}]
_WEEKS = [{"week": 1, "vle_clicks": 60.0, "spsvi_weekly": 0.25}, {"week": 10, "vle_clicks": 40.0, "spsvi_weekly": 0.45}]


def test_raw_posts_only_and_raw_weeks_only_rejected(auth_headers):
    """1 & 2. Raw social posts only OR raw weekly records only must be rejected (422)."""
    client = TestClient(app)
    hdrs = auth_headers("academic_staff")

    r_posts_only = client.post("/predict", json={**_BASE, "social_posts": _POSTS}, headers=hdrs)
    assert r_posts_only.status_code == 422
    assert "late_term_spsvi_delta" in r_posts_only.json()["detail"]

    r_weeks_only = client.post("/predict", json={**_BASE, "weekly_records": _WEEKS}, headers=hdrs)
    assert r_weeks_only.status_code == 422
    assert "sentiment_trend_slope" in r_weeks_only.json()["detail"]


def test_inf_and_nan_rejected_strictly(auth_headers):
    """3. Positive infinity, negative infinity, and NaN are explicitly rejected."""
    for bad in [float("inf"), float("-inf"), float("nan")]:
        df_bad = pd.DataFrame([{**_BASE, "sentiment_trend_slope": bad, "late_term_spsvi_delta": 0.1}])
        with pytest.raises(ValueError, match="non-finite"):
            engineer_multimodal_features(df_bad, strict=True)

    # Raw JSON strings for Inf/-Inf/NaN or invalid values rejected by FastAPI with 422
    client = TestClient(app)
    hdrs = auth_headers("academic_staff")
    for bad_col in ["sentiment_trend_slope", "late_term_spsvi_delta"]:
        for bad_val in ["Infinity", "-Infinity", "NaN"]:
            r = client.post(
                "/predict",
                content=f'{{"id_student": 1, "mean_assessment_score": 55.0, "min_assessment_score": 45.0, "total_vle_clicks": 480.0, "spsvi_score": 0.42, "sentiment_trend_slope": 0.0, "late_term_spsvi_delta": 0.0, "{bad_col}": "{bad_val}"}}',
                headers={**hdrs, "Content-Type": "application/json"},
            )
            assert r.status_code == 422


def test_conflicting_raw_and_precomputed_rejected(auth_headers):
    """4. Conflicting raw + precomputed inputs are rejected with ValueError / HTTP 422."""
    client = TestClient(app)
    hdrs = auth_headers("academic_staff")

    r_conflict_posts = client.post(
        "/predict",
        json={**_BASE, "social_posts": _POSTS, "weekly_records": _WEEKS, "sentiment_trend_slope": 0.99},
        headers=hdrs,
    )
    assert r_conflict_posts.status_code == 422

    r_conflict_weeks = client.post(
        "/predict",
        json={**_BASE, "social_posts": _POSTS, "weekly_records": _WEEKS, "late_term_spsvi_delta": -0.50},
        headers=hdrs,
    )
    assert r_conflict_weeks.status_code == 422

    df_in = pd.DataFrame([{**_BASE, "sentiment_trend_slope": 0.1, "late_term_spsvi_delta": 0.1}])
    posts_df = pd.DataFrame([{"id_student": 888001, "week": 1, "sentiment_polarity": 0.5}])
    with pytest.raises(ValueError, match="Conflicting inputs"):
        engineer_multimodal_features(df_in, posts_df=posts_df, strict=True)


def test_valid_raw_and_precomputed_single_batch_and_cohort(auth_headers):
    """5, 6, 7 & 8. Valid raw-only, precomputed-only, single, batch, cohort, and explainability workflows."""
    client = TestClient(app)
    hdrs = auth_headers("academic_staff")
    raw_req = {**_BASE, "social_posts": _POSTS, "weekly_records": _WEEKS}
    pre_req = {**_BASE, "sentiment_trend_slope": -0.20, "late_term_spsvi_delta": 0.20}

    r1 = client.post("/predict", json=raw_req, headers=hdrs)
    r2 = client.post("/predict", json=pre_req, headers=hdrs)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["risk_probability"] == pytest.approx(r2.json()["risk_probability"], abs=1e-6)

    # Batch validation: valid batch succeeds, invalid item in batch returns 422
    rb_ok = client.post("/predict/batch", json={"students": [raw_req, pre_req]}, headers=hdrs)
    assert rb_ok.status_code == 200 and rb_ok.json()["count"] == 2

    rb_bad = client.post("/predict/batch", json={"students": [raw_req, {**_BASE, "social_posts": _POSTS}]}, headers=hdrs)
    assert rb_bad.status_code == 422

    assert client.post("/explain/predict", json=raw_req, headers=hdrs).status_code == 200
    assert client.get("/fairness/audit", headers=hdrs).status_code == 200
