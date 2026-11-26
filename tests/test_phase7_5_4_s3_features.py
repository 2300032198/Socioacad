"""Phase 7.5.4 Stage S3 tests: Tier-1 feature engineering, leakage guards, and dual-track splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.oulad_tier1_pipeline import (
    BASE_NUMERIC_FEATURES,
    CUTOFF_HORIZONS,
    DERIVED_TIER1_FEATURES,
    EXCLUDED_BLOCKLIST,
    NUMERIC_FEATURES,
    OuladTier1FeaturePipeline,
    compute_sha256,
    engineer_tier1_features,
    get_track_a_inner_folds,
    split_track_a_grouped,
    split_track_b_chronological,
)

DATA_DIR = Path("data/processed/oulad_canonical")


@pytest.mark.parametrize("t_cut", CUTOFF_HORIZONS)
def test_s3_horizon_schemas_and_blocklist_enforcement(t_cut: int):
    t_path = DATA_DIR / f"tier1_features_t{t_cut}.parquet"
    assert t_path.exists(), f"Missing Stage S3 output {t_path}"
    df = pd.read_parquet(t_path)

    for col in BASE_NUMERIC_FEATURES + DERIVED_TIER1_FEATURES:
        assert col in df.columns, f"Missing feature {col} in T{t_cut}"

    # Verify zero protected demographic columns exist in Tier-1 feature tables
    for demo_col in ("gender", "region", "highest_education", "imd_band", "age_band", "disability"):
        assert demo_col not in df.columns

    # Verify numeric feature counts (32 base + 10 derived = 42)
    assert len(BASE_NUMERIC_FEATURES) == 32
    assert len(DERIVED_TIER1_FEATURES) == 10
    assert len(NUMERIC_FEATURES) == 42


def test_s3_derived_formulas_and_denominator_zero_safety():
    sample = pd.DataFrame({
        "code_module": ["AAA", "BBB"],
        "code_presentation": ["2013J", "2014B"],
        "id_student": [1, 2],
        "num_of_prev_attempts": [0, 1],
        "studied_credits": [0, 60],
        "date_registration": [-20.0, np.nan],
        "module_presentation_length": [268, 240],
        "assessments_submitted_count": [0, 2],
        "mean_assessment_score": [0.0, 80.0],
        "min_assessment_score": [0.0, 70.0],
        "max_assessment_score": [0.0, 90.0],
        "avg_submission_delay": [0.0, -2.0],
        "late_submission_ratio": [0.0, 0.0],
        "banked_assessment_count": [0, 0],
        "weighted_assessment_score": [0.0, 82.0],
        "has_submitted_assessment": [0, 1],
        "total_vle_clicks": [0.0, 100.0],
        "pre_start_clicks": [0.0, 10.0],
        "recent_14d_clicks": [0.0, 40.0],
        "recent_7d_clicks": [0.0, 20.0],
        "vle_interaction_records": [0, 25],
        "avg_clicks_per_record": [0.0, 4.0],
        "vle_click_std": [0.0, 2.0],
        "active_vle_days": [0, 14],
        "unique_vle_sites": [0, 10],
        "avg_clicks_per_active_day": [0.0, 7.14],
        "clicks_oucontent": [0.0, 50.0],
        "clicks_forumng": [0.0, 10.0],
        "clicks_quiz": [0.0, 25.0],
        "clicks_resource": [0.0, 10.0],
        "clicks_subpage": [0.0, 5.0],
        "clicks_homepage": [0.0, 0.0],
        "clicks_url": [0.0, 0.0],
        "clicks_ouwiki": [0.0, 0.0],
        "has_vle_activity": [0, 1],
        "is_at_risk": [1, 0],
        "final_result": ["Fail", "Pass"],
        "date_unregistration": [np.nan, np.nan],
    })

    eng = engineer_tier1_features(sample, t_cut=56)
    row0 = eng.loc[eng["id_student"] == 1].iloc[0]
    row1 = eng.loc[eng["id_student"] == 2].iloc[0]

    assert row0["log_total_vle_clicks"] == 0.0
    assert row0["clicks_per_credit"] == 0.0
    assert row0["recent_14d_click_share"] == 0.0
    assert row0["forum_to_content_ratio"] == 0.0
    assert row0["is_october_intake"] == 1

    assert np.isclose(row1["vle_consistency_rate"], 14.0 / 56.0)
    assert np.isclose(row1["score_range"], 20.0)
    assert np.isclose(row1["clicks_per_credit"], 100.0 / 60.0)
    assert np.isclose(row1["forum_to_content_ratio"], 10.0 / 51.0)
    assert row1["is_october_intake"] == 0


def test_s3_track_a_grouped_zero_overlap_and_train_only_fit():
    df = pd.read_parquet(DATA_DIR / "tier1_features_t56.parquet")
    splits = split_track_a_grouped(df)
    train_df, test_df = splits["train"], splits["test"]

    assert set(train_df["id_student"]).isdisjoint(set(test_df["id_student"]))
    inner_folds = get_track_a_inner_folds(train_df)
    assert len(inner_folds) == 5
    for tr_idx, val_idx in inner_folds:
        assert set(train_df.iloc[tr_idx]["id_student"]).isdisjoint(set(train_df.iloc[val_idx]["id_student"]))

    pipe = OuladTier1FeaturePipeline(t_cut=56)
    X_tr = pipe.fit_transform(train_df)
    X_te = pipe.transform(test_df)

    assert X_tr.shape[1] == X_te.shape[1] == 49
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()
    for blocked in EXCLUDED_BLOCKLIST:
        assert not any(blocked in f for f in pipe.feature_names_out_), f"Blocked {blocked} leaked!"


def test_s3_track_b_chronological_disjoint_and_unseen_ccc_handling():
    df = pd.read_parquet(DATA_DIR / "tier1_features_t56.parquet")
    splits = split_track_b_chronological(df)

    assert len(splits["train"]) == 11430
    assert len(splits["val_full"]) == 6213
    assert len(splits["val_disjoint"]) == 5634
    assert len(splits["test_full"]) == 8879
    assert len(splits["test_disjoint"]) == 7699

    # CCC is absent from 2013 train and present in 2014B/2014J
    assert "CCC" not in set(splits["train"]["code_module"])
    assert "CCC" in set(splits["val_full"]["code_module"])
    assert "CCC" in set(splits["test_full"]["code_module"])

    pipe = OuladTier1FeaturePipeline(t_cut=56)
    X_tr = pipe.fit_transform(splits["train"])
    X_va = pipe.transform(splits["val_disjoint"])
    X_te = pipe.transform(splits["test_disjoint"])

    # 42 numeric + 6 known 2013 modules = 48 columns
    assert X_tr.shape[1] == 48
    assert X_va.shape == (5634, 48)
    assert X_te.shape == (7699, 48)
    assert np.isfinite(X_tr).all() and np.isfinite(X_va).all() and np.isfinite(X_te).all()

    # Verify CCC rows receive all-zero module OHE vector cleanly
    ccc_mask = (splits["test_disjoint"]["code_module"] == "CCC").values
    ohe_slice = X_te[ccc_mask, 42:]
    assert np.all(ohe_slice == 0.0)


def test_s3_manifest_and_checksum_integrity():
    manifest_path = DATA_DIR / "tier1_feature_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["phase"] == "7.5.4-S3"
    assert manifest["base_numeric_feature_count"] == 32
    assert manifest["derived_feature_count"] == 10
    assert manifest["total_numeric_feature_count"] == 42

    for fname, expected_sha in manifest["output_checksums_sha256"].items():
        assert compute_sha256(DATA_DIR / fname) == expected_sha
