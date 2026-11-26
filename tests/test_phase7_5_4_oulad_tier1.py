"""Phase 7.5.4 Stage S6: Consolidated End-to-End Verification & Regression Suite."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.ensemble.oulad_tier1_trainer import apply_calibrator
from src.features.oulad_tier1_pipeline import (
    OuladTier1FeaturePipeline,
    compute_sha256,
    get_track_a_inner_folds,
    split_track_a_grouped,
)

DATA_DIR = Path("data/processed/oulad_canonical")
RELEASE_V110 = Path("models/releases/v1.1.0")
RELEASE_V120 = Path("models/releases/v1.2.0")
REPORT_V120 = Path("reports/oulad_v1_2_0")
LATEST_PTR = Path("models/releases/latest.txt")

EXPECTED_V110_SHA256 = {
    "best_model.joblib": "d3e1e850dfbcd423adf83c60a86c24db4fc6d2a4c7356d1ecfca700b76595829",
    "calibrator_and_threshold.joblib": "ebaeb85b5c887538e36f6450a98943be4d45cd4ceccb0feb75f9f7bed90a3d5e",
    "manifest.json": "8e166367611f41a02f5d1915b6bb420fdb55c91410d5fc212b53dbc6a587cf27",
    "preprocessing_pipeline.joblib": "8589ed610b386416c3e8837e3fffe43a40e719efa5ffcda84c62b11dc7c1ed5d",
    "shap_background.npy": "0bbb70261d8f04c311e78925939411fec0a31e429d960027d6a24697d6e60af1",
}

EXPECTED_V120_SHA256 = {
    "best_model.joblib": "a24194bfc32bbedc86fc5370858c1390911b72489eae7ced77e2b27f909bf4ab",
    "calibrator_and_threshold.joblib": "80bef94c3bce98e650621c13e5c0787a4abb8750ef42d9e49973a5a868bfa893",
    "manifest.json": "5eb40870fe2524396193898787623abedc269f1fa0074063b6a756b9030a1c18",
    "preprocessing_pipeline.joblib": "f5f5f69301899abb815f055a1d2d4ab594cd69446567156b3d3ed1872a8690d7",
    "shap_background.npy": "04e97845c122cf78db2357d816eb20e4d4975d3a094bff6f277c720306775c99",
}


# ---------------------------------------------------------------------------
# Group A: apply_calibrator unit tests (Platt, Isotonic, clipping, stability)
# ---------------------------------------------------------------------------

def test_s6_apply_calibrator_platt_and_boundary_stability():
    rng = np.random.default_rng(42)
    raw = np.linspace(0.05, 0.95, 100)
    y = (raw + rng.normal(0, 0.1, size=100) > 0.5).astype(int)
    logits = np.log(raw / (1.0 - raw)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs", random_state=42).fit(logits, y)

    cal_bundle = {"method": "platt", "calibrator": lr}
    probe = np.array([0.0, 1e-12, 0.25, 0.5, 0.75, 1.0 - 1e-12, 1.0, -0.5, 1.5])
    out = apply_calibrator(cal_bundle, probe)

    assert out.shape == probe.shape
    assert np.isfinite(out).all()
    assert np.all((out >= 0.0) & (out <= 1.0))
    # Monotonicity across interior points
    assert out[2] <= out[3] <= out[4]


def test_s6_apply_calibrator_isotonic_and_boundary_stability():
    raw = np.linspace(0.05, 0.95, 100)
    y = (raw > 0.5).astype(int)
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw, y)

    cal_bundle = {"method": "isotonic", "calibrator": iso}
    probe = np.array([-1.0, 0.0, 1e-12, 0.3, 0.7, 1.0 - 1e-12, 1.0, 2.0])
    out = apply_calibrator(cal_bundle, probe)

    assert out.shape == probe.shape
    assert np.isfinite(out).all()
    assert np.all((out >= 0.0) & (out <= 1.0))
    assert np.all(np.diff(out) >= -1e-12)


# ---------------------------------------------------------------------------
# Group B: Fold-level OOF isolation, coverage, train-only fit, determinism
# ---------------------------------------------------------------------------

def test_s6_fold_level_oof_isolation_and_train_only_preprocessing():
    df = pd.read_parquet(DATA_DIR / "tier1_features_t56.parquet")
    train_df = split_track_a_grouped(df)["train"]

    folds_run1 = get_track_a_inner_folds(train_df, n_splits=5)
    folds_run2 = get_track_a_inner_folds(train_df, n_splits=5)
    assert len(folds_run1) == 5

    all_val_indices = []
    for (tr1, va1), (tr2, va2) in zip(folds_run1, folds_run2):
        # Deterministic fold indices
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)
        # Zero student-ID overlap per fold
        assert set(train_df.iloc[tr1]["id_student"]).isdisjoint(set(train_df.iloc[va1]["id_student"]))
        all_val_indices.append(va1)

    # 100% OOF coverage without duplicates
    combined_val = np.concatenate(all_val_indices)
    assert len(combined_val) == len(train_df)
    assert np.array_equal(np.sort(combined_val), np.arange(len(train_df)))

    # Train-only preprocessing isolation check on fold 0
    tr0, va0 = folds_run1[0]
    pipe = OuladTier1FeaturePipeline(t_cut=56)
    X_tr0 = pipe.fit_transform(train_df.iloc[tr0])
    X_va0 = pipe.transform(train_df.iloc[va0])
    assert X_tr0.shape[1] == X_va0.shape[1] == 49
    # Standardized training fold columns have zero mean
    assert np.allclose(np.mean(X_tr0[:, :42], axis=0), 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# Group C: Consolidated S1-S5 integration, exclusions, alignment, zero PII
# ---------------------------------------------------------------------------

def test_s6_consolidated_s1_to_s5_integration():
    etl_manifest = json.loads((DATA_DIR / "etl_manifest.json").read_text(encoding="utf-8"))
    s3_manifest = json.loads((DATA_DIR / "tier1_feature_manifest.json").read_text(encoding="utf-8"))
    v120_manifest = json.loads((RELEASE_V120 / "manifest.json").read_text(encoding="utf-8"))

    # Cross-stage checksum chain (S2 -> S3 -> S4)
    assert s3_manifest["input_checksums_sha256"]["cohort_t56.parquet"] == etl_manifest["output_checksums_sha256"]["cohort_t56.parquet"]
    assert v120_manifest["input_t56_sha256"] == s3_manifest["output_checksums_sha256"]["tier1_features_t56.parquet"]

    # Holdout alignment & zero PII (S4 -> S5)
    preds = pd.read_parquet(REPORT_V120 / "t56_track_a_holdout_predictions.parquet")
    assert len(preds) == 5305

    fairness_text = (REPORT_V120 / "fairness_audit.json").read_text(encoding="utf-8")
    assert "id_student" not in fairness_text
    fairness = json.loads(fairness_text)
    assert fairness["holdout_rows_audited"] == 5305

    # Demographic exclusion in SHAP & v1.2.0
    shap_df = pd.read_csv(REPORT_V120 / "shap_global_importance.csv")
    assert len(shap_df) == 49
    for demo in ("gender", "region", "highest_education", "imd_band", "age_band", "disability"):
        assert not any(demo in f for f in v120_manifest["feature_names"])
        assert not any(demo in f for f in shap_df["feature_name"])


# ---------------------------------------------------------------------------
# Group D: Release checksums, latest.txt, and exact inference parity
# ---------------------------------------------------------------------------

def test_s6_release_checksums_and_v120_inference_parity():
    assert LATEST_PTR.read_text(encoding="utf-8").strip() == "v1.1.0"

    for fname, expected_sha in EXPECTED_V110_SHA256.items():
        assert compute_sha256(RELEASE_V110 / fname) == expected_sha
    for fname, expected_sha in EXPECTED_V120_SHA256.items():
        assert compute_sha256(RELEASE_V120 / fname) == expected_sha

    # Inference parity: preprocessing -> best_model -> apply_calibrator == frozen holdout predictions
    preds = pd.read_parquet(REPORT_V120 / "t56_track_a_holdout_predictions.parquet")
    t56_df = pd.read_parquet(DATA_DIR / "tier1_features_t56.parquet")
    holdout_df = preds[["code_module", "code_presentation", "id_student"]].merge(
        t56_df, on=["code_module", "code_presentation", "id_student"], how="inner", validate="one_to_one"
    )
    assert len(holdout_df) == len(preds) == 5305

    pipe = joblib.load(RELEASE_V120 / "preprocessing_pipeline.joblib")
    model = joblib.load(RELEASE_V120 / "best_model.joblib")
    cal_bundle = joblib.load(RELEASE_V120 / "calibrator_and_threshold.joblib")

    X_hold = pipe.transform(holdout_df)
    raw_probs = model.predict_proba(X_hold)[:, 1]
    cal_probs = apply_calibrator(cal_bundle, raw_probs)
    cal_labels = (cal_probs >= cal_bundle["threshold"]).astype(int)

    np.testing.assert_allclose(cal_probs, preds["pred_prob"].to_numpy(), atol=1e-7)
    np.testing.assert_array_equal(cal_labels, preds["pred_label"].to_numpy())
