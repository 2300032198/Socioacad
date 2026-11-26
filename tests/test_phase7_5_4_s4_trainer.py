"""Phase 7.5.4 Stage S4 tests: Grouped & temporal trainer, OOF calibration, CIs, and v1.2.0 offline release."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from src.ensemble.oulad_tier1_trainer import student_clustered_bootstrap_ci

RELEASE_V120 = Path("models/releases/v1.2.0")
REPORT_V120 = Path("reports/oulad_v1_2_0")
LATEST_PTR = Path("models/releases/latest.txt")


def test_s4_offline_v120_release_bundle_and_v110_preservation():
    assert LATEST_PTR.read_text(encoding="utf-8").strip() == "v1.1.0"

    for fname in (
        "best_model.joblib",
        "preprocessing_pipeline.joblib",
        "calibrator_and_threshold.joblib",
        "shap_background.npy",
        "manifest.json",
    ):
        assert (RELEASE_V120 / fname).exists(), f"Missing v1.2.0 artifact: {fname}"

    manifest = json.loads((RELEASE_V120 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["release_version"] == "v1.2.0"
    assert manifest["serving_status"] == "OFFLINE_RESEARCH_ONLY"
    assert manifest["primary_horizon_day"] == 56
    assert manifest["feature_count"] == 49

    for demo in ("gender", "region", "highest_education", "imd_band", "age_band", "disability"):
        assert not any(demo in f for f in manifest["feature_names"]), f"Demographic {demo} leaked into v1.2.0!"

    bg = np.load(RELEASE_V120 / "shap_background.npy")
    assert bg.shape[1] == 49
    assert np.isfinite(bg).all()

    cal_bundle = joblib.load(RELEASE_V120 / "calibrator_and_threshold.joblib")
    assert cal_bundle["method"] in ("platt", "isotonic")
    assert 0.1 <= cal_bundle["threshold"] <= 0.9


def test_s4_evaluation_reports_cover_horizons_tracks_and_disaggregation():
    summary_path = REPORT_V120 / "oulad_v1_2_0_evaluation_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for h in ("T28", "T56", "T84"):
        assert h in summary["horizons"]
        h_obj = summary["horizons"][h]
        ci = h_obj["track_a_holdout"]["metrics_with_95_ci"]["roc_auc"]
        assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]
        assert ci["point"] > 0.65

        tb = h_obj["track_b_chronological"]
        for split_key in ("val_full", "val_disjoint", "test_full", "test_disjoint"):
            assert split_key in tb
            assert "ccc_cold_start" in tb[split_key]
            assert "known_modules" in tb[split_key]

        disagg = h_obj["track_a_holdout"]["disaggregated_outcomes"]
        for outcome in ("Fail", "Withdrawn", "Pass", "Distinction"):
            assert outcome in disagg
            assert disagg[outcome]["count"] > 0

        sens = h_obj["pre_cutoff_withdrawal_sensitivity"]
        assert sens["pre_cutoff_rows"] > 0


def test_s4_student_clustered_bootstrap_ci_bounds():
    rng = np.random.default_rng(42)
    ids = np.repeat(np.arange(100), 2)
    y_true = np.tile([0, 1], 100)
    y_prob = np.clip(y_true * 0.6 + rng.uniform(0.1, 0.35, size=200), 0.01, 0.99)
    cis = student_clustered_bootstrap_ci(y_true, y_prob, ids, threshold=0.5, n_boot=100, seed=42)
    for k in ("roc_auc", "pr_auc", "f1", "balanced_accuracy", "brier"):
        assert cis[k]["ci_low"] <= cis[k]["point"] <= cis[k]["ci_high"]
