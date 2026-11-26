# SOCIOACAD_NET_SOURCE_PACKAGE_INDEX.md

**Project:** SocioAcad-Net — A Cluster-Aware, Attention-Fusion Ensemble for Predicting Student Academic Performance from Digital and Social Media Behaviour
**Package Date:** 2026-11-27
**Root Directory:** `/Users/ganeshnukavarapu/Desktop/capstone 2`

---

## 1. Project Overview

SocioAcad-Net is a full-stack machine-learning research and production system that predicts whether university students are at risk of academic failure. It fuses three data modalities:

| Modality | Source | Key Features |
|---|---|---|
| Academic / VLE | OULAD dataset | Assessment scores, VLE click patterns, submission timing |
| Social / Sentiment | Synthetic social posts | VADER sentiment, posting frequency, late-night activity |
| Peer interaction | Synthetic graph | NetworkX degree/betweenness centrality, PageRank, clustering coefficient |

**Production model:** CatBoost_Tuned (`v1.1.0`), 57 features, AUC-ROC 0.940, threshold 0.27  
**Research model:** `v1.2.0` (demographics-excluded fairness variant)  
**Dashboard:** Streamlit interactive web application  
**API:** FastAPI REST backend  
**Database:** SQLite (interventions, alerts, preferences, audit log)

---

## 2. Complete Project Directory Tree (excluding venv, __pycache__, .git)

```
capstone 2/
├── .streamlit/
│   └── config.toml                          # Streamlit server config (port 8501)
├── configs/
│   └── config.yaml                          # Hyperparameters, model settings, paths
├── data/
│   ├── archive/legacy_v1/                   # Legacy data provenance manifest
│   ├── oulad_canonical/                     # OULAD source CSVs (raw academic data)
│   ├── processed/
│   │   ├── master_student_features.csv      # Main 1,200-student tabular dataset
│   │   ├── weekly_student_sequences.csv     # 12-week VLE/social sequence data
│   │   └── oulad_canonical/                 # Tier-1 feature parquets (t28/t56/t84)
│   ├── raw/                                 # Raw OULAD CSV extracts
│   ├── socioacad_support.db                 # SQLite: interventions, alerts, audit log
│   └── synthetic/                           # Social posts CSV, peer graph JSON
├── models/
│   ├── clustering/dbpc_model.joblib         # Trained DBPC cluster model (binary)
│   ├── ensemble/                            # Base learner & CCSE meta-learner (binary)
│   ├── releases/
│   │   ├── latest.txt                       # Points to v1.1.0
│   │   ├── v1.1.0/manifest.json             # Production release metadata & metrics
│   │   └── v1.2.0/manifest.json             # Research release metadata
│   └── tea/                                 # TEA-GRU weights, embeddings, attention CSVs
├── notebooks/
│   └── socioacad_exploratory.ipynb          # EDA notebook
├── reports/
│   ├── ethics_and_consent_report.md         # GDPR/FERPA compliance document
│   ├── experiments/registry.csv             # Experiment tracking registry
│   ├── figures/                             # Benchmark plots (PNG)
│   ├── metrics/                             # Ablation CSV, model comparison CSV
│   ├── oulad_v1_2_0/                        # v1.2.0 evaluation evidence
│   └── oulad_v1_2_0_publication/            # Publication-ready tables and figures
├── src/
│   ├── api/
│   │   ├── auth.py                          # JWT, PBKDF2 auth, RBAC dependency
│   │   ├── main.py                          # FastAPI app, 24 routes
│   │   └── schemas.py                       # Pydantic request/response models
│   ├── attention/
│   │   ├── dl_models.py                     # MLP, TabNet, LSTM, Transformer models
│   │   ├── tea_gru.py                       # TEA-GRU: PyTorch GRU + self-attention
│   │   └── trainer.py                       # Training loop for DL models
│   ├── clustering/
│   │   └── dbpc.py                          # DBPC: K-Means / GMM / DBSCAN persona clustering
│   ├── dashboard/
│   │   ├── app.py                           # Streamlit entry point, auth gate, navigation
│   │   ├── data_service.py                  # Dataset loading, scoring, export helpers
│   │   ├── sections.py                      # All 13 dashboard page renderers
│   │   ├── security.py                      # Dashboard RBAC, session validation
│   │   └── theme.py                         # CSS design system, chart theme
│   ├── ensemble/
│   │   ├── advanced_trainer.py              # Full ML training pipeline + Optuna tuning
│   │   ├── base_learners.py                 # RF, XGBoost, SVM, MLP base learner wrappers
│   │   ├── baselines.py                     # Logistic Regression and Decision Tree baselines
│   │   ├── ccse_meta.py                     # CCSE cluster-conditioned stacking meta-learner
│   │   └── oulad_tier1_trainer.py           # OULAD Tier-1 training pipeline
│   ├── explain/
│   │   ├── alerting.py                      # Natural-language early-warning alert generator
│   │   ├── database.py                      # SQLite ORM: interventions, alerts, prefs, audit
│   │   ├── oulad_fairness_mitigation_study.py  # P5-S3 fairness study (5305 observations)
│   │   ├── oulad_fairness_shap_audit.py     # SHAP-based fairness audit
│   │   ├── risk_engine.py                   # Risk tier classification, uncertainty, fairness
│   │   └── shap_explainer.py                # SHAP TreeExplainer wrapper, top-k drivers
│   ├── features/
│   │   ├── network_features.py              # NetworkX graph centrality feature extraction
│   │   ├── oulad_tier1_pipeline.py          # Tier-1 canonical OULAD feature pipeline
│   │   ├── pipeline.py                      # StudentFeaturePipeline (sklearn Pipeline)
│   │   ├── preprocessor.py                  # Multimodal feature engineering (57 features)
│   │   ├── sentiment_analyzer.py            # VADER sentiment analysis
│   │   ├── sequence_builder.py              # 12-week longitudinal tensor builder
│   │   └── spsvi.py                         # SPSVI: Social-Psychological Sentiment & Vulnerability Index
│   ├── ingestion/
│   │   ├── etl.py                           # Master ETL consolidation engine
│   │   ├── oulad_canonical_etl.py           # Canonical OULAD ETL (Tier-1)
│   │   ├── oulad_loader.py                  # OULAD CSV loader and schema validator
│   │   └── social_layer.py                  # Synthetic social post generator
│   ├── reports/
│   │   └── oulad_publication_synthesis.py   # P5-S2A publication artifact synthesizer
│   └── utils/
│       ├── generate_plots.py                # Matplotlib/Seaborn plot generators
│       ├── logger.py                        # Structured logging configuration
│       ├── metrics.py                       # Classification metrics, lead-time metric
│       └── model_registry.py               # Model bundle save/load, ExperimentRegistry
├── tests/                                   # 70 test functions across 18 modules
├── APPLICATION_RUNTIME_VERIFICATION_REPORT.md
├── DASHBOARD_IMPORT_ERROR_FIX_REPORT.md
├── STREAMLIT_CONNECTION_REFUSED_DIAGNOSTIC_REPORT.md
├── README.md
├── configs/config.yaml
├── pytest.ini
├── requirements.txt
└── run_pipeline.py                          # Master CLI pipeline runner
```

---

## 3. Frontend Framework and Entry Points

| Item | Value |
|---|---|
| Framework | Streamlit 1.50.0 |
| Entry point | `src/dashboard/app.py` |
| Launch command | `.venv_mac/bin/streamlit run src/dashboard/app.py` |
| Default URL | `http://localhost:8501` |
| Theme/CSS | `src/dashboard/theme.py` → `inject_design_system()` |
| Configuration | `.streamlit/config.toml` |

There is no separate React/Vue/Node frontend. All UI is rendered server-side by Streamlit.

---

## 4. Backend Framework and Entry Points

| Item | Value |
|---|---|
| Framework | FastAPI + Uvicorn |
| Entry point | `src/api/main.py` → `app` |
| Launch command | `.venv_mac/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000` |
| Default URL | `http://127.0.0.1:8000` |
| API docs | `http://127.0.0.1:8000/docs` |
| Auth | `src/api/auth.py` — PBKDF2-SHA256 passwords, HMAC-SHA256 JWT |
| Schemas | `src/api/schemas.py` — Pydantic v2 models |

---

## 5. Dashboard Entry Point

`src/dashboard/app.py` — Streamlit app with:
1. `sys.path` guard (project root insertion)
2. `st.set_page_config()` — wide layout, `🎓` icon
3. `check_auth_configuration()` — fail-closed env-var gate
4. Login page (unauthenticated) → `authenticate_dashboard_user()`
5. Navigation sidebar → role-filtered section list
6. Section dispatcher → calls one of 13 `render_*()` functions

---

## 6. All Dashboard Pages and Their Implementation Files

| Page | Renderer Function | File | RBAC |
|---|---|---|---|
| Overview | `render_overview()` | `sections.py:87` | admin, academic_staff |
| Students | `render_students()` | `sections.py:197` | admin, academic_staff |
| Prediction | `render_prediction()` | `sections.py:313` | admin, academic_staff |
| Batch Prediction | `render_batch_prediction()` | `sections.py:473` | admin, academic_staff |
| Risk Analysis | `render_risk_analysis()` | `sections.py:549` | admin, academic_staff |
| Early Warning | `render_early_warning()` | `sections.py:608` | admin, academic_staff |
| AI Recommendations | `render_ai_recommendations()` | `sections.py:751` | admin, academic_staff |
| Academic Analytics | `render_academic_analytics()` | `sections.py:799` | admin, academic_staff |
| Model Laboratory | `render_model_laboratory()` | `sections.py:841` | admin, researcher |
| Explainability | `render_explainability()` | `sections.py:899` | admin, researcher |
| Reports | `render_reports()` | `sections.py:947` | admin, academic_staff |
| Data Management | `render_data_management()` | `sections.py:1045` | admin |
| Settings | `render_settings()` | `sections.py:1080` | admin, academic_staff |

---

## 7. All API Endpoints and Their Implementation Files

All routes in `src/api/main.py`:

| Method | Path | Auth | Role | Description |
|---|---|---|---|---|
| GET | `/health` | None | Public | System health, model version, feature count |
| POST | `/auth/token` | None | Public | Login → JWT |
| GET | `/auth/me` | JWT | Any | Current user profile |
| POST | `/predict` | JWT | admin, academic_staff | Single-student risk prediction |
| POST | `/predict/batch` | JWT | admin, academic_staff | Batch risk prediction (up to 500) |
| POST | `/explain/predict` | JWT | admin, academic_staff | Prediction + SHAP explanation |
| GET | `/models/metrics` | JWT | admin, academic_staff, researcher | All model holdout metrics |
| GET | `/models/comparison` | JWT | admin, academic_staff, researcher | Model comparison table |
| GET | `/explain/importance` | JWT | admin, academic_staff, researcher | Global SHAP feature importance |
| GET | `/training/status` | JWT | admin | Training status, experiment registry |
| POST | `/risk/assess` | JWT | admin, academic_staff | Cohort-level risk assessment |
| GET | `/fairness/audit` | JWT | admin, researcher | Subgroup fairness report |
| GET | `/interventions` | JWT | admin, academic_staff | List interventions |
| POST | `/interventions` | JWT | admin, academic_staff | Create intervention record |
| PATCH | `/interventions/{id}` | JWT | admin, academic_staff | Update intervention progress |
| GET | `/alerts` | JWT | admin, academic_staff | List risk alerts |
| POST | `/alerts/sync` | JWT | admin | Re-score cohort and generate alerts |
| PATCH | `/alerts/{id}` | JWT | admin, academic_staff | Update alert status |
| GET | `/alerts/preferences` | JWT | admin, academic_staff | Notification preferences |
| PUT | `/alerts/preferences` | JWT | admin, academic_staff | Save notification preferences |

---

## 8. Database Schema and Table Names

**Database:** `data/socioacad_support.db` (SQLite)  
**ORM:** `src/explain/database.py` → `SupportDatabase` class

| Table | Columns | Purpose |
|---|---|---|
| `interventions` | `id`, `id_student`, `teacher_name`, `intervention_note`, `recommended_actions`, `follow_up_date`, `status`, `created_at`, `baseline_score`, `baseline_risk_prob`, `followup_score`, `followup_risk_prob` | Educator intervention tracking |
| `alerts` | `id`, `id_student`, `severity`, `risk_probability`, `alert_message`, `risk_drivers`, `protective_factors`, `status`, `acknowledged_by`, `resolution_note`, `created_at`, `updated_at` | Automated early-warning alerts |
| `notification_preferences` | `advisor_id`, `email_enabled`, `min_severity`, `digest_frequency`, `updated_at` | Per-advisor notification settings |
| `audit_log` | `id`, `actor`, `action`, `detail`, `timestamp` | Security audit trail |

---

## 9. All Machine Learning Models and Their Implementation Files

### Production serving model (v1.1.0)
| Item | Value |
|---|---|
| Algorithm | CatBoost (gradient boosted trees) — `CatBoost_Tuned` |
| Features | 57 (academic + VLE + social + network + SPSVI) |
| Calibration | Isotonic regression |
| Threshold | 0.27 (optimised for ≥70% at-risk recall) |
| AUC-ROC | 0.940 |
| AUC-PR | 0.794 |
| F1 at-risk | 0.708 |
| Binary | `models/releases/v1.1.0/best_model.joblib` |
| Manifest | `models/releases/v1.1.0/manifest.json` |

### Research model (v1.2.0)
| Item | Value |
|---|---|
| Algorithm | CatBoost (demographics-excluded fairness variant) |
| Features | 49 (demographics removed) |
| Purpose | Fairness research; not used for serving |
| Manifest | `models/releases/v1.2.0/manifest.json` |

### Other implemented models
| Model | File | Purpose |
|---|---|---|
| DBPC (K-Means/GMM/DBSCAN) | `src/clustering/dbpc.py`, `models/clustering/dbpc_model.joblib` | Student persona clustering |
| TEA-GRU (PyTorch) | `src/attention/tea_gru.py`, `models/tea/tea_model.pt` | Temporal sequence attention |
| MLP (Tabular) | `src/attention/dl_models.py` | Deep learning baseline |
| TabNet | `src/attention/dl_models.py` | Deep learning baseline |
| LSTM, Transformer | `src/attention/dl_models.py` | Sequence baselines |
| CCSE meta-learner | `src/ensemble/ccse_meta.py` | Cluster-conditioned stacking |
| RF, XGBoost, SVM, LightGBM | `src/ensemble/base_learners.py`, `advanced_trainer.py` | Base learner ensemble |
| Logistic Regression, Decision Tree | `src/ensemble/baselines.py` | Baselines |

---

## 10. Training and Inference Pipeline Locations

| Component | File |
|---|---|
| Master CLI runner | `run_pipeline.py` |
| ETL consolidation | `src/ingestion/etl.py` |
| OULAD canonical ETL | `src/ingestion/oulad_canonical_etl.py` |
| Feature engineering | `src/features/preprocessor.py` → `engineer_multimodal_features()` |
| Sklearn pipeline | `src/features/pipeline.py` → `StudentFeaturePipeline` |
| Advanced training + Optuna | `src/ensemble/advanced_trainer.py` → `run_advanced_training_pipeline()` |
| OULAD Tier-1 training | `src/ensemble/oulad_tier1_trainer.py` |
| Model bundle save/load | `src/utils/model_registry.py` → `save_production_bundle()`, `load_production_bundle()` |
| Inference (API) | `src/api/main.py` → `_score_dataframe()` |
| Inference (dashboard) | `src/dashboard/data_service.py` → `score_students_live()`, `predict_single_with_explanation()` |

---

## 11. Explainability and Fairness Implementation Locations

| Component | File | Key Function |
|---|---|---|
| SHAP explainer | `src/explain/shap_explainer.py` | `SocioAcadSHAPExplainer.explain_student()` |
| SHAP global importance | `src/api/main.py` `/explain/importance` | Returns top feature attributions |
| Natural-language alert | `src/explain/alerting.py` | `generate_student_alert_summary()` |
| Risk tier classification | `src/explain/risk_engine.py` | `classify_risk_tier()` |
| Prediction uncertainty | `src/explain/risk_engine.py` | `compute_prediction_uncertainty()` |
| Warning indicators | `src/explain/risk_engine.py` | `detect_warning_indicators()` |
| Evidence recommendations | `src/explain/risk_engine.py` | `generate_evidence_recommendations()` |
| Subgroup fairness | `src/explain/risk_engine.py` | `evaluate_subgroup_fairness()` |
| Fairness API | `src/api/main.py` `/fairness/audit` | Threshold, subgroup TPR/FPR |
| Fairness study (P5-S3) | `src/explain/oulad_fairness_mitigation_study.py` | 5,305-obs study, 6 protected attributes |
| SHAP fairness audit | `src/explain/oulad_fairness_shap_audit.py` | SHAP-based group attribution |
| Dashboard explainability | `src/dashboard/sections.py` → `render_explainability()` | Interactive SHAP vis |

---

## 12. Authentication and RBAC Implementation Locations

| Component | File | Key Function/Class |
|---|---|---|
| Password hashing | `src/api/auth.py` | `hash_password()` — PBKDF2-HMAC-SHA256, 260k iters |
| Password verification | `src/api/auth.py` | `verify_password()` — constant-time |
| JWT creation | `src/api/auth.py` | `create_access_token()` — HMAC-SHA256 |
| JWT validation | `src/api/auth.py` | `decode_access_token()` |
| User store | `src/api/auth.py` | `load_user_store()` — from `SOCIOACAD_USERS_JSON` |
| FastAPI dependency | `src/api/auth.py` | `get_current_user()`, `require_roles()` |
| Dashboard auth | `src/dashboard/security.py` | `authenticate_dashboard_user()`, `validate_session_token()` |
| Dashboard RBAC | `src/dashboard/security.py` | `authorize_section()`, `get_allowed_sections()` |
| Student data filter | `src/dashboard/security.py` | `filter_authorized_students()` |
| Config check | `src/dashboard/security.py` | `check_auth_configuration()` |
| Roles supported | `src/api/auth.py` | `admin`, `academic_staff`, `researcher` |

---

## 13. Model Release Versions and Metadata Locations

| Version | Status | Manifest | Artifacts |
|---|---|---|---|
| `v1.1.0` | **Production serving** | `models/releases/v1.1.0/manifest.json` | `best_model.joblib`, `calibrator_and_threshold.joblib`, `preprocessing_pipeline.joblib`, `shap_background.npy` |
| `v1.2.0` | Research-only (demographics excluded) | `models/releases/v1.2.0/manifest.json` | Same artifact set |
| Pointer | `models/releases/latest.txt` → `v1.1.0` | | |

---

## 14. Tests and Their Coverage

**Total:** 65 passing tests across 18 test modules.

| Test Module | Focus |
|---|---|
| `test_spsvi.py` | SPSVI formula correctness |
| `test_clustering.py` | DBPC persona clustering |
| `test_tea_gru.py` | PyTorch attention shape and gradient |
| `test_ensemble.py` | Base learner and CCSE stacking |
| `test_phase3_pipeline.py` | Feature engineering pipeline |
| `test_phase4_frontend.py` | Dashboard data service |
| `test_phase5_early_warning.py` | Alerting and early-warning system |
| `test_phase7_2_2_hardening.py` | Input validation hardening |
| `test_phase7_2_parity.py` | Raw vs. pre-computed feature parity |
| `test_phase7_5_2a_security.py` | API security (auth, CORS, payload limits) |
| `test_phase7_5_2b_security.py` | RBAC boundary enforcement |
| `test_phase7_5_2c_privacy.py` | Privacy (PII leakage prevention) |
| `test_phase7_5_4_oulad_tier1.py` | OULAD Tier-1 pipeline |
| `test_phase7_5_4_s3_features.py` | Tier-1 feature engineering |
| `test_phase7_5_4_s4_trainer.py` | OULAD trainer |
| `test_phase7_5_4_s5_audit.py` | SHAP fairness audit |
| `test_phase7_5_5_p5_s2a_publication.py` | Publication artifact provenance |
| `test_phase7_5_5_p5_s3_fairness_study.py` | Fairness study correctness |

---

## 15. Configuration and Dependency Files

| File | Purpose |
|---|---|
| `configs/config.yaml` | Hyperparameters, model architecture, paths, SHAP settings |
| `requirements.txt` | 25 Python dependencies (FastAPI, Streamlit, scikit-learn, CatBoost, XGBoost, PyTorch, SHAP, etc.) |
| `pytest.ini` | `pythonpath = .`, `testpaths = tests` |
| `.streamlit/config.toml` | Port 8501, headless mode, telemetry off |
| `.gitignore` | Excludes venvs, caches, secrets |

---

## 16. Features Requiring Excluded Datasets or Binaries for Full Verification

| Feature | Dependency | Status |
|---|---|---|
| Live model inference | `v1.1.0/best_model.joblib` (binary excluded from ZIP) | REQUIRES BINARY |
| SHAP explanations | `v1.1.0/shap_background.npy` (binary excluded) | REQUIRES BINARY |
| DBPC clustering | `models/clustering/dbpc_model.joblib` (binary excluded) | REQUIRES BINARY |
| TEA-GRU embeddings | `models/tea/tea_model.pt` (binary excluded) | REQUIRES BINARY |
| Cohort scoring | `data/processed/master_student_features.csv` (CSV excluded) | REQUIRES DATASET |
| Alerts sync | `master_student_features.csv` + model binary | REQUIRES BOTH |
| OULAD Tier-1 training | `data/oulad_canonical/*.csv` (raw data excluded) | REQUIRES DATASETS |

Manifests, metadata, and evaluation reports are included. Architecture and logic can be fully inspected from source code alone.

---

## 17. Missing or Inaccessible Source Files

None. All 70 Python source files are present. The project has no TypeScript, JavaScript, React, or other frontend framework files — the entire UI is Streamlit (Python).
