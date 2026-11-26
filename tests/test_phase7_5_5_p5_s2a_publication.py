"""Phase 7.5.5 Stage P5-S2A tests: Track A publication synthesis tables, figures, and provenance."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.features.oulad_tier1_pipeline import compute_sha256

PUB_DIR = Path("reports/oulad_v1_2_0_publication")
SRC_DIR = Path("reports/oulad_v1_2_0")


def test_p5_s2a_tables_and_figures_exist_and_non_empty():
    manifest_path = PUB_DIR / "publication_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["phase"] == "7.5.5-P5-S2A"
    assert len(manifest["output_checksums_sha256"]) == 12

    for rel_path, expected_sha in manifest["output_checksums_sha256"].items():
        full = PUB_DIR / rel_path
        assert full.exists(), f"Missing publication artifact: {full}"
        assert full.stat().st_size > 0
        assert compute_sha256(full) == expected_sha


def test_p5_s2a_4model_ablation_and_fairness_table_fidelity():
    t1 = pd.read_csv(PUB_DIR / "tables/table1_track_a_4model_ablation.csv")
    assert len(t1) == 12  # 3 horizons x 4 models
    assert set(t1["horizon"]) == {"T28", "T56", "T84"}
    assert set(t1["model"]) == {"Logistic Regression", "LightGBM", "XGBoost", "CatBoost"}
    assert t1.isna().sum().sum() == 0

    t4 = pd.read_csv(PUB_DIR / "tables/table4_subgroup_fairness_summary.csv")
    assert len(t4) == 6
    assert (t4["total_rows"] == 5305).all()

    # Verify original frozen S4/S5 evidence remains untouched
    manifest = json.loads((PUB_DIR / "publication_manifest.json").read_text(encoding="utf-8"))
    for fname, expected_sha in manifest["input_checksums_sha256"].items():
        assert compute_sha256(SRC_DIR / fname) == expected_sha
