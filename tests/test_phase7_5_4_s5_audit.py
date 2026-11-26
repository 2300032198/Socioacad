"""Phase 7.5.4 Stage S5 tests: Post-hoc fairness audit & 49-feature Academic+VLE SHAP importance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain.oulad_fairness_shap_audit import (
    PROTECTED_ATTRIBUTES,
    compute_fairness_audit,
    compute_global_shap_importance,
)
from src.features.oulad_tier1_pipeline import compute_sha256

DATA_DIR = Path("data/processed/oulad_canonical")
RELEASE_V120 = Path("models/releases/v1.2.0")
REPORT_V120 = Path("reports/oulad_v1_2_0")
LATEST_PTR = Path("models/releases/latest.txt")


def test_s5_fairness_audit_coverage_missing_imd_and_zero_pii():
    audit_path = REPORT_V120 / "fairness_audit.json"
    assert audit_path.exists()
    raw_text = audit_path.read_text(encoding="utf-8")
    assert "id_student" not in raw_text

    audit = json.loads(raw_text)
    assert audit["phase"] == "7.5.4-S5"
    assert audit["holdout_rows_audited"] == 5305
    assert audit["pii_exported"] is False
    assert tuple(audit["protected_attributes"]) == PROTECTED_ATTRIBUTES

    for attr in PROTECTED_ATTRIBUTES:
        attr_obj = audit["attributes"][attr]
        assert attr_obj["total_rows_audited"] == 5305
        assert attr_obj["min_subgroup_n"] >= 40
        assert attr_obj["max_tpr_gap"] >= 0.0
        assert attr_obj["max_fpr_gap"] >= 0.0
        assert attr_obj["max_demographic_parity_gap"] >= 0.0

    # Verify Missing IMD group preserved with exact 227 rows
    assert "Missing" in audit["attributes"]["imd_band"]["subgroups"]
    assert audit["attributes"]["imd_band"]["subgroups"]["Missing"]["n"] == 227


def test_s5_shap_global_importance_49_features_and_zero_demographics():
    shap_path = REPORT_V120 / "shap_global_importance.csv"
    assert shap_path.exists()
    df = pd.read_csv(shap_path)

    assert list(df.columns) == ["rank", "feature_name", "mean_abs_shap", "mean_shap"]
    assert len(df) == 49
    assert list(df["rank"]) == list(range(1, 50))
    assert np.isfinite(df["mean_abs_shap"]).all()
    assert (df["mean_abs_shap"] >= 0.0).all()

    manifest = json.loads((RELEASE_V120 / "manifest.json").read_text(encoding="utf-8"))
    assert set(df["feature_name"]) == set(manifest["feature_names"])

    for demo in PROTECTED_ATTRIBUTES:
        assert not any(demo in f for f in df["feature_name"]), f"Demographic {demo} in SHAP output!"


def test_s5_reproducibility_and_release_integrity():
    assert LATEST_PTR.read_text(encoding="utf-8").strip() == "v1.1.0"

    # Verify deterministic reproducibility of fairness & SHAP outputs against saved artifacts
    recomputed_fairness = compute_fairness_audit()
    saved_fairness = json.loads((REPORT_V120 / "fairness_audit.json").read_text(encoding="utf-8"))
    assert recomputed_fairness == saved_fairness

    recomputed_shap = compute_global_shap_importance()
    saved_shap = pd.read_csv(REPORT_V120 / "shap_global_importance.csv")
    pd.testing.assert_frame_equal(recomputed_shap, saved_shap)

    # Verify v1.2.0 checksums intact
    manifest = json.loads((RELEASE_V120 / "manifest.json").read_text(encoding="utf-8"))
    for fname, expected_sha in manifest["artifact_checksums_sha256"].items():
        assert compute_sha256(RELEASE_V120 / fname) == expected_sha
