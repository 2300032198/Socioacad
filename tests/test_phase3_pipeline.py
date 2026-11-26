import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.attention.dl_models import fit_predict_sequence_model, fit_predict_tabular_mlp
from src.features.pipeline import LEAKAGE_COLUMNS, StudentFeaturePipeline
from src.features.preprocessor import engineer_multimodal_features
from src.utils.model_registry import load_production_bundle


def _sample_student_df(n: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id_student": np.arange(1000, 1000 + n),
        "code_module": rng.choice(["AAA", "BBB"], size=n),
        "code_presentation": rng.choice(["2013J", "2014J"], size=n),
        "gender": rng.choice(["M", "F"], size=n),
        "highest_education": rng.choice(["A Level or Equivalent", "HE Qualification"], size=n),
        "imd_band": rng.choice(["10-20%", "50-60%"], size=n),
        "age_band": rng.choice(["0-35", "35-55"], size=n),
        "num_of_prev_attempts": rng.integers(0, 2, size=n),
        "studied_credits": rng.choice([60, 120], size=n),
        "disability": rng.choice(["N", "Y"], size=n),
        "mean_assessment_score": rng.uniform(35, 90, size=n),
        "min_assessment_score": rng.uniform(25, 85, size=n),
        "assessments_taken": np.full(n, 3),
        "avg_submission_date": rng.uniform(53, 60, size=n),
        "total_vle_clicks": rng.uniform(250, 1000, size=n),
        "avg_weekly_clicks": rng.uniform(20, 85, size=n),
        "vle_click_std": rng.uniform(5, 25, size=n),
        "total_late_night_clicks": rng.uniform(80, 250, size=n),
        "vle_late_night_fraction": rng.uniform(0.1, 0.5, size=n),
        "mean_sentiment": rng.uniform(-0.3, 0.5, size=n),
        "sentiment_std": rng.uniform(0.3, 0.7, size=n),
        "sentiment_volatility": rng.uniform(0.3, 0.7, size=n),
        "negative_post_ratio": rng.uniform(0.1, 0.7, size=n),
        "positive_post_ratio": rng.uniform(0.2, 0.8, size=n),
        "posting_frequency": rng.integers(10, 90, size=n),
        "late_night_ratio": rng.uniform(0.1, 0.7, size=n),
        "avg_response_latency_hrs": rng.uniform(4, 25, size=n),
        "engagement_diversity": rng.uniform(1.3, 2.0, size=n),
        "degree_centrality": rng.uniform(0.003, 0.008, size=n),
        "betweenness_centrality": rng.uniform(0.0, 0.02, size=n),
        "pagerank": rng.uniform(0.0005, 0.0015, size=n),
        "clustering_coefficient": rng.uniform(0.05, 0.8, size=n),
        "peer_connection_count": rng.integers(3, 10, size=n),
        "spsvi_score": rng.uniform(0.2, 0.6, size=n),
        "sentiment_trend_slope": rng.uniform(-0.1, 0.1, size=n),
        "late_term_spsvi_delta": rng.uniform(-0.1, 0.1, size=n),
        "latent_risk": rng.uniform(0.0, 1.0, size=n),
        "socioacad_risk_prob": rng.uniform(0.0, 1.0, size=n),
        "final_result": rng.choice(["Pass", "Fail"], size=n),
        "is_at_risk": rng.integers(0, 2, size=n),
    })


def test_data_validation_and_duplicate_handling():
    df = _sample_student_df(20)
    df_dup = pd.concat([df, df.iloc[:3]], ignore_index=True)
    cleaned, report = StudentFeaturePipeline.validate_dataframe(df_dup, require_target=True)
    assert len(cleaned) == 20
    assert report["duplicate_rows_removed"] == 3

    with pytest.raises(ValueError):
        StudentFeaturePipeline.validate_dataframe(pd.DataFrame())
    with pytest.raises(ValueError):
        StudentFeaturePipeline.validate_dataframe(df.drop(columns=["is_at_risk"]), require_target=True)


def test_leakage_prevention_and_train_only_fit():
    df = engineer_multimodal_features(_sample_student_df(50))
    train_df, test_df = df.iloc[:35], df.iloc[35:]

    pipe = StudentFeaturePipeline(use_scaler=True, winsorize=True)
    X_tr = pipe.fit_transform(train_df)
    X_te = pipe.transform(test_df)

    assert X_tr.shape[0] == 35
    assert X_te.shape[0] == 15
    assert X_tr.shape[1] == X_te.shape[1]

    for col in LEAKAGE_COLUMNS:
        assert not any(col in f for f in pipe.feature_names_out_), f"Leakage column {col} found in output!"
    assert "assessments_taken" not in pipe.feature_names_out_
    assert "sentiment_volatility" not in pipe.feature_names_out_


def test_dl_models_reproducible_and_valid_probs():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(40, 12)).astype(np.float32)
    y_tr = rng.integers(0, 2, size=40)
    X_val = rng.normal(size=(16, 12)).astype(np.float32)
    y_val = rng.integers(0, 2, size=16)

    vp, ep, _ = fit_predict_tabular_mlp(X_tr, y_tr, X_val, y_val, X_val, epochs=5, seed=42)
    assert vp.shape == (16,)
    assert np.all((vp >= 0.0) & (vp <= 1.0))

    X_seq_tr = rng.normal(size=(30, 12, 6)).astype(np.float32)
    X_seq_val = rng.normal(size=(12, 12, 6)).astype(np.float32)
    for m_type in ["tea_gru_v2", "attention_lstm", "transformer"]:
        svp, sep, _, _, _, _ = fit_predict_sequence_model(
            m_type, X_seq_tr, y_tr[:30], X_seq_val, y_val[:12], X_seq_val, epochs=3, seed=42
        )
        assert svp.shape == (12,)
        assert np.all((svp >= 0.0) & (svp <= 1.0))


def test_production_bundle_serialization_and_consistency():
    bundle = load_production_bundle()
    df = _sample_student_df(5)
    enriched = engineer_multimodal_features(df)
    X1 = bundle["pipeline"].transform(enriched)
    X2 = bundle["pipeline"].transform(enriched)
    np.testing.assert_allclose(X1, X2)

    p1 = bundle["model"].predict_proba(X1)[:, 1]
    p2 = bundle["model"].predict_proba(X2)[:, 1]
    np.testing.assert_allclose(p1, p2)


def test_api_endpoints_and_error_handling(auth_headers):
    client = TestClient(app)
    hdrs = auth_headers("admin")

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    payload = {
        "id_student": 999001,
        "mean_assessment_score": 45.0,
        "min_assessment_score": 32.0,
        "total_vle_clicks": 310.0,
        "spsvi_score": 0.54,
        "late_night_ratio": 0.48,
        "avg_response_latency_hrs": 22.0,
        "sentiment_trend_slope": -0.05,
        "late_term_spsvi_delta": 0.08,
    }
    r_pred = client.post("/predict", json=payload, headers=hdrs)
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert body["advisory_only"] is True
    assert body["risk_tier"] in {"CRITICAL", "MODERATE", "ON_TRACK"}

    r_batch = client.post("/predict/batch", json={"students": [payload, payload]}, headers=hdrs)
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 2

    r_expl = client.post("/explain/predict", json=payload, headers=hdrs)
    assert r_expl.status_code == 200
    assert "positive_contributing_factors" in r_expl.json()
    assert "negative_contributing_factors" in r_expl.json()

    # Invalid score (>100) triggers Pydantic 422 validation error
    bad_payload = {**payload, "mean_assessment_score": 150.0}
    assert client.post("/predict", json=bad_payload, headers=hdrs).status_code == 422

    assert client.get("/models/metrics", headers=hdrs).status_code == 200
    assert client.get("/models/comparison", headers=hdrs).status_code == 200
    assert client.get("/explain/importance", headers=hdrs).status_code == 200
    assert client.get("/training/status", headers=hdrs).status_code == 200
