"""Phase 7.5.5 Stage P5-S3 tests: Fairness disparity, Academic vs VLE SHAP, and threshold sensitivity."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.features.oulad_tier1_pipeline import compute_sha256

PUB_DIR = Path("reports/oulad_v1_2_0_publication")
RELEASE_V120 = Path("models/releases/v1.2.0")
LATEST_PTR = Path("models/releases/latest.txt")


def test_p5_s3_fairness_study_coverage_uncertainty_and_zero_pii():
    study_path = PUB_DIR / "fairness_mitigation_study.json"
    assert study_path.exists()
    raw = study_path.read_text(encoding="utf-8")
    assert "id_student" not in raw

    study = json.loads(raw)
    assert study["phase"] == "7.5.5-P5-S3"
    assert study["holdout_rows_audited"] == 5305
    assert study["pii_exported"] is False
    assert sum(study["feature_partition_counts"].values()) == 49

    for attr in ("highest_education", "imd_band", "region"):
        assert attr in study["focus_attributes"]
        subgroups = study["focus_attributes"][attr]["subgroups"]
        assert sum(v["n"] for v in subgroups.values()) == 5305
        for sg_stats in subgroups.values():
            assert sg_stats["tpr_ci_95"][0] <= sg_stats["tpr"] <= sg_stats["tpr_ci_95"][1]
            assert 0.0 <= sg_stats["academic_shap_share"] <= 1.0
            assert 0.0 <= sg_stats["vle_shap_share"] <= 1.0

    assert "Missing" in study["focus_attributes"]["imd_band"]["subgroups"]
    assert study["focus_attributes"]["imd_band"]["subgroups"]["Missing"]["n"] == 227


def test_p5_s3_threshold_sensitivity_and_release_preservation():
    sens_df = pd.read_csv(PUB_DIR / "tables/table5_fairness_threshold_sensitivity.csv")
    assert len(sens_df) == 6
    assert set(sens_df["threshold"]) == {0.25, 0.30, 0.36, 0.40, 0.45, 0.50}
    assert sens_df.isna().sum().sum() == 0

    assert LATEST_PTR.read_text(encoding="utf-8").strip() == "v1.1.0"
    manifest = json.loads((RELEASE_V120 / "manifest.json").read_text(encoding="utf-8"))
    for fname, expected_sha in manifest["artifact_checksums_sha256"].items():
        assert compute_sha256(RELEASE_V120 / fname) == expected_sha
