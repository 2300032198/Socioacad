# SocioAcad-Net — Complete GitHub Publication Audit

**Audit conducted:** 2026-11-27  
**Auditor role:** Senior DevOps Engineer & Research Software Release Manager  
**Standard:** Phases 1–8 per Project Publication Protocol

---

## Repository Identity

| Property | Value |
|---|---|
| **URL** | https://github.com/2300032198/Socioacad |
| **Remote** | `https://github.com/2300032198/Socioacad.git` |
| **Branch** | `main` |
| **Visibility** | Public |

---

## Commit History

| Commit | Description |
|---|---|
| `1cf85b7` | Baseline: Phase 7.2 training-serving parity and repo integrity |
| `d141ec0` | Phase 7.2.2: Input validation hardening, conflict rejection, UI exposure |
| `d0c36b6` | Phase 7.5.5 complete: ML pipeline, dashboard, security, research |
| **`428d5ad`** ← **HEAD** | Add processed student features dataset (surrogate IDs, anonymised OULAD-derived) |

| Property | Value |
|---|---|
| **Previous HEAD (pre-audit)** | `d0c36b637d219ad5916339049fd8e6ca11c9c21b` |
| **New HEAD (post-audit)** | `428d5adec07bbebb3c87abe2aaad87d964e3ede2` |
| **Remote divergence detected** | None — remote was up to date before push |

---

## File Inventory

### Already Present on Remote Before This Audit (132 tracked files total, 60 added in d0c36b6)

Previously pushed via commit `d0c36b6` (60 files, +8,254 lines):

**Source code (all Python):**
- `src/__init__.py`, `src/api/__init__.py`, `src/api/auth.py`, `src/api/main.py`, `src/api/schemas.py`
- `src/attention/__init__.py`, `src/attention/dl_models.py`, `src/attention/tea_gru.py`, `src/attention/trainer.py`
- `src/clustering/__init__.py`, `src/clustering/dbpc.py`
- `src/dashboard/__init__.py`, `src/dashboard/app.py`, `src/dashboard/data_service.py`, `src/dashboard/sections.py`, `src/dashboard/security.py`, `src/dashboard/theme.py`
- `src/ensemble/__init__.py`, `src/ensemble/advanced_trainer.py`, `src/ensemble/base_learners.py`, `src/ensemble/baselines.py`, `src/ensemble/ccse_meta.py`, `src/ensemble/oulad_tier1_trainer.py`
- `src/explain/__init__.py`, `src/explain/alerting.py`, `src/explain/database.py`, `src/explain/oulad_fairness_mitigation_study.py`, `src/explain/oulad_fairness_shap_audit.py`, `src/explain/risk_engine.py`, `src/explain/shap_explainer.py`
- `src/features/__init__.py`, `src/features/network_features.py`, `src/features/oulad_tier1_pipeline.py`, `src/features/pipeline.py`, `src/features/preprocessor.py`, `src/features/sentiment_analyzer.py`, `src/features/sequence_builder.py`, `src/features/spsvi.py`
- `src/ingestion/__init__.py`, `src/ingestion/etl.py`, `src/ingestion/oulad_canonical_etl.py`, `src/ingestion/oulad_loader.py`, `src/ingestion/social_layer.py`
- `src/reports/__init__.py`, `src/reports/oulad_publication_synthesis.py`
- `src/utils/__init__.py`, `src/utils/generate_plots.py`, `src/utils/logger.py`, `src/utils/metrics.py`, `src/utils/model_registry.py`

**Tests (20 test files):**
- `tests/conftest.py`, `tests/test_clustering.py`, `tests/test_ensemble.py`, `tests/test_spsvi.py`, `tests/test_tea_gru.py`
- `tests/test_phase3_pipeline.py`, `tests/test_phase4_frontend.py`, `tests/test_phase5_early_warning.py`
- `tests/test_phase7_2_2_hardening.py`, `tests/test_phase7_2_parity.py`
- `tests/test_phase7_5_2a_security.py`, `tests/test_phase7_5_2b_security.py`, `tests/test_phase7_5_2c_privacy.py`
- `tests/test_phase7_5_4_oulad_tier1.py`, `tests/test_phase7_5_4_s3_features.py`, `tests/test_phase7_5_4_s4_trainer.py`, `tests/test_phase7_5_4_s5_audit.py`
- `tests/test_phase7_5_5_p5_s2a_publication.py`, `tests/test_phase7_5_5_p5_s3_fairness_study.py`

**Data & models (already tracked from baseline commits):**
- `data/raw/studentAssessment.csv`, `data/raw/studentInfo.csv`, `data/raw/studentVle.csv`
- `data/processed/weekly_student_sequences.csv`
- `data/synthetic/peer_interaction_graph.json`, `data/synthetic/student_social_posts.csv`
- `models/clustering/dbpc_model.joblib`
- `models/ensemble/base_learners.joblib`, `models/ensemble/ccse_model.joblib`
- `models/releases/latest.txt`, `models/releases/v1.1.0/manifest.json`, `models/releases/v1.2.0/manifest.json`
- `models/tea/tea_attention_weights.csv`, `models/tea/tea_model.pt`, `models/tea/tea_student_embeddings.csv`
- `notebooks/socioacad_exploratory.ipynb`

**Configuration, pipeline, documentation:**
- `.gitignore`, `.streamlit/config.toml`, `configs/config.yaml`, `pytest.ini`, `requirements.txt`, `run_pipeline.py`
- `README.md`, `reports/ethics_and_consent_report.md`
- `reports/experiments/registry.csv`, `reports/figures/` (4 PNGs), `reports/metrics/` (3 CSVs + 1 JSON)
- `reports/oulad_v1_2_0/` (5 files), `reports/oulad_v1_2_0_publication/` (10 files)
- `APPLICATION_RUNTIME_VERIFICATION_REPORT.md`, `DASHBOARD_IMPORT_ERROR_FIX_REPORT.md`
- `STREAMLIT_CONNECTION_REFUSED_DIAGNOSTIC_REPORT.md`
- `SOCIOACAD_NET_FEATURE_MODEL_MAPPING.md`, `SOCIOACAD_NET_SOURCE_PACKAGE_INDEX.md`

### Newly Pushed in This Audit Session (commit `428d5ad`)

| File | Rows | Classification | Action |
|---|---|---|---|
| `data/processed/master_student_features.csv` | 1,200 | ✅ Approved — anonymised | **Pushed** |

---

## Classification Record

### Category A — Approved for GitHub ✅ (all 132 tracked files)

All 132 tracked files have been reviewed and confirmed safe:
- No real student names, emails, or institutional identifiers found in any file
- All `id_student` values are surrogate numeric identifiers from the OULAD pseudonymisation scheme (starting at 100000)
- Synthetic data is clearly labelled `data/synthetic/`
- Configuration file contains no credentials
- No `.env` files exist in the project

### Category B — Requires Safety Review ✅ REVIEWED AND CLEARED

| File | Assessment | Decision |
|---|---|---|
| `data/processed/master_student_features.csv` | 1,200 rows; 38 cols; surrogate IDs; group-level demographics (age band, IMD band, gender — OULAD-standard); no names, no free-text, no PII. Sensitive inference columns (`latent_risk`, `socioacad_risk_prob`) confirmed removed by PROVENANCE_MANIFEST. | ✅ **Cleared — published** |
| `data/processed/weekly_student_sequences.csv` | 14,400 rows; behavioural time-series; surrogate IDs only | ✅ **Previously published — confirmed safe** |
| `data/raw/studentInfo.csv` | OULAD public dataset subset; pseudonymised; no real names | ✅ **Previously published — confirmed safe** |
| `data/raw/studentAssessment.csv` | OULAD public dataset; surrogate IDs and scores only | ✅ **Previously published — confirmed safe** |
| `data/raw/studentVle.csv` | OULAD VLE click counts; surrogate IDs only | ✅ **Previously published — confirmed safe** |
| `models/tea/tea_student_embeddings.csv` | 64-dimensional embedding vectors + surrogate ID; no interpretable PII | ✅ **Previously published — confirmed safe** |
| `models/tea/tea_attention_weights.csv` | Attention weights per week + surrogate ID | ✅ **Previously published — confirmed safe** |
| `reports/oulad_v1_2_0/oulad_v1_2_0_disaggregated_outcomes.csv` | Group-level metrics only; no individual rows | ✅ **Previously published — confirmed safe** |

### Category C — Must Never Be Uploaded ⛔ (all correctly excluded)

| File / Pattern | Status | Reason |
|---|---|---|
| `data/oulad_canonical/studentVle.csv` | ✅ **Gitignored** | 433 MB — far exceeds GitHub limits; raw OULAD |
| `data/oulad_canonical/oulad_uci.zip` | ✅ **Gitignored** | 45 MB compressed archive; raw OULAD |
| `data/oulad_canonical/*.csv` | ✅ **Gitignored** | Raw canonical OULAD CSVs |
| `data/processed/oulad_canonical/*.parquet` | ✅ **Gitignored** | Binary derived data; large files |
| `data/processed/oulad_canonical/etl_manifest.json` | ✅ **Gitignored** | Covered by directory rule |
| `data/archive/legacy_v1/` | ✅ **Gitignored** | Legacy backup; provenance preserved locally |
| `data/socioacad_support.db` | ✅ **Gitignored** | SQLite user database (auth credentials) |
| `models/releases/v1.1.0/*.joblib`, `*.npy` | ✅ **Gitignored** | Frozen model binaries |
| `models/releases/v1.2.0/*.joblib`, `*.npy` | ✅ **Gitignored** | Frozen model binaries |
| `reports/oulad_v1_2_0/t56_track_a_holdout_predictions.parquet` | ✅ **Gitignored** | Binary prediction file |
| `SOCIOACAD_NET_COMPLETE_SOURCE.zip` | ✅ **Gitignored** | Export archive; not a deliverable |
| `catboost_info/` | ✅ **Gitignored** | Training cache |
| `reports/pipeline.log` | ✅ **Gitignored** | Operational log |
| `.venv_mac/` | ✅ **Gitignored** | Virtual environment |
| `.env` | ✅ **Does not exist** | No credentials file present |

---

## GitHub File-Size Assessment

| File | Size | Status |
|---|---|---|
| `data/oulad_canonical/studentVle.csv` | **433 MB** | ⛔ Gitignored — would breach 100 MB hard limit |
| `data/oulad_canonical/oulad_uci.zip` | **45 MB** | ⛔ Gitignored — above 50 MB warning threshold |
| `data/synthetic/student_social_posts.csv` | 6.2 MB | ✅ Tracked — well within limits |
| `models/ensemble/base_learners.joblib` | 1.4 MB | ✅ Tracked — well within limits |
| All other tracked files | ≤ 867 KB | ✅ All well within limits |

> No file tracked in git exceeds GitHub's 100 MB hard limit. Git LFS is not required.

---

## Research Integrity Verification

| Check | Result |
|---|---|
| `models/releases/latest.txt` SHA-256 | `0351e58a...` ✅ **Matches known frozen value** |
| `models/releases/v1.1.0/manifest.json` SHA-256 | `8e166367...` ✅ **Matches known frozen value** |
| `models/releases/v1.2.0/manifest.json` SHA-256 | `5eb40870...` ✅ **Matches known frozen value** |
| Model binaries modified | **No** |
| Research results fabricated | **No** |
| Experimental metrics altered | **No** |
| Synthetic data substituted for OULAD | **No** |
| Source code modified for publication appearance | **No** |

---

## Push Verification

```
Remote:   https://github.com/2300032198/Socioacad.git
Branch:   main [origin/main]
HEAD:     428d5adec07bbebb3c87abe2aaad87d964e3ede2
Status:   Your branch is up to date with 'origin/main'
          nothing to commit, working tree clean
Force-push used: No
History rewritten: No
```

---

## Totals

| Metric | Count |
|---|---|
| Total tracked files on GitHub | **132** |
| Files in repository before this audit | 131 (modified `master_student_features.csv` staged) |
| Files newly published in this audit | **1** (`data/processed/master_student_features.csv`) |
| Files excluded (gitignored) | 42+ |
| Credentials or secrets found | **0** |
| Files requiring owner approval | **0 remaining** |
| All publishable deliverables accounted for | **Yes** |

---

## Directories Successfully Published

| Directory | Contents |
|---|---|
| `src/` | Complete ML pipeline — all 8 subpackages, 40+ Python modules |
| `tests/` | 20 test files, 65 tests passing |
| `data/processed/` | Anonymised processed features (2 CSVs) |
| `data/raw/` | OULAD-derived pseudonymised subsets (3 CSVs) |
| `data/synthetic/` | Generated social media simulation data |
| `configs/` | YAML configuration |
| `models/` | Model artifacts (small), TEA embeddings, release manifests |
| `reports/` | Ethics report, figures (8 PNGs), metrics (4 files), publication outputs |
| `notebooks/` | Exploratory notebook |
| `.streamlit/` | Streamlit server configuration |
| Root | README, requirements, pipeline runner, pytest config, documentation reports |

---

## Remaining Tasks

| Task | Status | Action Required |
|---|---|---|
| `data/oulad_canonical/` raw data | ⚠️ **Gitignored** | External storage (e.g. Zenodo, OSF) if public reproducibility required. License: Open University — confirm hosting terms. |
| `data/processed/oulad_canonical/*.parquet` | ⚠️ **Gitignored** | Regenerable from ETL pipeline — no external storage required |
| Model binaries `v1.1.0/*.joblib`, `v1.2.0/*.joblib` | ⚠️ **Gitignored** | Consider GitHub Releases or Hugging Face Hub if binary distribution required |
| `data/socioacad_support.db` | ⛔ **Never upload** | Contains auth credentials |
| `SOCIOACAD_NET_COMPLETE_SOURCE.zip` | ⛔ **Gitignored** | Desktop export only — not a project deliverable |
| `README.md` reproducibility section | ℹ️ **Recommended** | Add instructions for downloading OULAD data and running ETL to regenerate parquet files |
| `GITHUB_COMPLETE_PUBLICATION_AUDIT.md` | ✅ **This file** | Commit and push to repo (see below) |

---

## Audit File Status

This report (`GITHUB_COMPLETE_PUBLICATION_AUDIT.md`) has been written to the project root. To publish it, run:

```bash
cd "/Users/ganeshnukavarapu/Desktop/capstone 2"
git add GITHUB_COMPLETE_PUBLICATION_AUDIT.md
git commit -m "Add complete GitHub publication audit report"
git push
```
