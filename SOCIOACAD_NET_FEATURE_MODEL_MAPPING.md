# SOCIOACAD_NET_FEATURE_MODEL_MAPPING.md

**Project:** SocioAcad-Net
**Date:** 2026-11-27

This document maps every implemented dashboard feature to its frontend implementation file, backend API, data source, algorithm, and output. Evidence is drawn directly from source code inspection.

---

## Feature Classification Key

- 🤖 **ML-powered** — uses a trained machine learning model
- 📊 **Statistical** — computes statistics from data, no trained model
- 📋 **Rule-based** — logic-driven decisions from thresholds or conditions
- 🗄️ **Database-driven** — reads/writes SQLite records
- 👁️ **Visualization-only** — renders charts/tables from existing data
- 🔐 **Administrative/security** — access control, session, configuration

---

## Dashboard Pages Feature Map

### Page 1 — Overview (`render_overview` · `sections.py:87`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Cohort-level risk summary cards | `sections.py:87` | `score_students_live()` → `POST /predict/batch` | `master_student_features.csv` | 🤖 CatBoost_Tuned v1.1.0 | At-risk count, ON_TRACK/AT_RISK/HIGH_RISK counts | ML |
| Risk distribution chart | `sections.py:87` | `score_students_live()` | `master_student_features.csv` | 🤖 CatBoost_Tuned | Plotly bar/pie of risk tiers | ML + Viz |
| Top risk drivers summary | `sections.py:87` | `SocioAcadSHAPExplainer` | `shap_background.npy` + live predictions | 🤖 SHAP TreeExplainer | Top 5 global feature importances | ML |
| Recent alerts ticker | `sections.py:87` | `GET /alerts` | `socioacad_support.db` → `alerts` table | 🗄️ SQLite query | Alert count by severity | DB |

---

### Page 2 — Students (`render_students` · `sections.py:197`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Student roster table | `sections.py:197` | `score_students_live()` | `master_student_features.csv` | 🤖 CatBoost_Tuned | Sortable table with risk_probability, risk_tier | ML |
| Student search/filter | `sections.py:197` | Local pandas filter | In-memory scored DataFrame | 📋 Rule: filter by name/ID/risk/module | Filtered student rows | Rule-based |
| Individual student profile | `sections.py:197` | `predict_single_with_explanation()` → `POST /explain/predict` | Student row features | 🤖 CatBoost + SHAP | Risk score, top drivers, protective factors | ML |
| Student detail modal | `sections.py:197` | `GET /interventions?id_student=X` | `socioacad_support.db` | 🗄️ SQLite | Past interventions for that student | DB |
| RBAC student filtering | `security.py:filter_authorized_students()` | None | In-memory | 🔐 Role: researcher cannot see PII | Filtered/masked rows | Security |

---

### Page 3 — Prediction (`render_prediction` · `sections.py:313`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Manual prediction form | `sections.py:313` | `predict_single_with_explanation()` → `POST /predict` | User-entered form values (57 fields) | 🤖 CatBoost_Tuned v1.1.0 | `risk_probability`, `risk_tier`, `is_at_risk` | ML |
| Input validation | `sections.py:313` | `schemas.py` Pydantic | Form inputs | 📋 Pydantic v2 validators | Validation errors, 422 HTTP | Rule-based |
| SHAP explanation waterfall | `sections.py:313` | `SocioAcadSHAPExplainer.explain_student()` | Preprocessed feature vector | 🤖 SHAP TreeExplainer | Top-4 risk drivers + protective factors | ML |
| NL alert summary | `sections.py:313` | `generate_student_alert_summary()` | Prediction output + SHAP | 📋 Template-based NL generation | Human-readable risk narrative | Rule-based |
| Prediction uncertainty | `sections.py:313` | `compute_prediction_uncertainty()` | `risk_probability`, threshold | 📊 Distance from threshold formula | Uncertainty band, confidence label | Statistical |
| Intervention form | `sections.py:313` | `POST /interventions` | User input | 🗄️ SQLite insert | Intervention record created | DB |

---

### Page 4 — Batch Prediction (`render_batch_prediction` · `sections.py:473`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| CSV upload and validation | `sections.py:473` | `validate_batch_csv()` | Uploaded CSV file | 📋 Column presence, type, range checks | Validation errors list | Rule-based |
| Batch scoring | `sections.py:473` | `POST /predict/batch` | Uploaded + validated CSV | 🤖 CatBoost_Tuned | Per-student risk_probability + risk_tier | ML |
| Results table | `sections.py:473` | Local render | Scored batch DataFrame | 👁️ Plotly/Streamlit table | Sortable scored results | Visualization |
| CSV/Excel/PDF export | `sections.py:473` | `generate_csv_bytes()`, `generate_excel_bytes()`, `generate_pdf_bytes()` | Scored results | 📋 fpdf2, openpyxl | Downloadable file | Rule-based |
| Spreadsheet injection sanitization | `data_service.py:sanitize_dataframe_for_export()` | None | Export data | 📋 Strips `=`, `+`, `-`, `@` prefixes | Safe export bytes | Rule-based |

---

### Page 5 — Risk Analysis (`render_risk_analysis` · `sections.py:549`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Risk tier breakdown chart | `sections.py:549` | `score_students_live()` | `master_student_features.csv` | 🤖 CatBoost_Tuned | Plotly chart: ON_TRACK / AT_RISK / HIGH_RISK | ML + Viz |
| Warning indicator table | `sections.py:549` | `detect_warning_indicators()` | Scored student rows | 📋 Threshold rules (scores, VLE decay, SPSVI) | Flagged warning conditions per student | Rule-based |
| Threshold sensitivity slider | `sections.py:549` | Local computation | Live probabilities | 📊 Recalculate counts at slider threshold | Dynamic risk count updates | Statistical |
| Subgroup risk breakdown | `sections.py:549` | `evaluate_subgroup_fairness()` | Scored + demographic data | 📊 Group TPR/FPR/positive rate | Fairness gap table per protected attribute | Statistical |

---

### Page 6 — Early Warning (`render_early_warning` · `sections.py:608`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Alert dashboard table | `sections.py:608` | `GET /alerts` | `socioacad_support.db` → `alerts` | 🗄️ SQLite | Alert list sorted by severity/date | DB |
| Resync cohort alerts | `sections.py:608` | `POST /alerts/sync` (admin only) | `master_student_features.csv` + model | 🤖 CatBoost_Tuned | Creates/updates `alerts` records for top-N at-risk students | ML + DB |
| Acknowledge / resolve alert | `sections.py:608` | `PATCH /alerts/{id}` | `alerts` table | 🗄️ SQLite update | Status updated to `ACKNOWLEDGED`/`RESOLVED` | DB |
| NL alert messages | `sections.py:608` | `generate_student_alert_summary()` | Prediction output | 📋 Template NL | Severity-tagged, reason-explained message | Rule-based |
| Notification preferences | `sections.py:608` | `GET/PUT /alerts/preferences` | `notification_preferences` table | 🗄️ SQLite | Email toggle, severity filter, digest frequency | DB |
| Lead-time indicator | `sections.py:608` | `compute_early_warning_lead_time()` | Scored sequences | 📊 Earliest-flagged-week computation | Weeks before failure detected | Statistical |

---

### Page 7 — AI Recommendations (`render_ai_recommendations` · `sections.py:751`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Evidence-based recommendations | `sections.py:751` | `generate_evidence_recommendations()` | SHAP drivers + student row | 📋 Rule: maps top-driver category to recommendation template | Prioritised intervention suggestions | Rule-based |
| Intervention creation | `sections.py:751` | `POST /interventions` | User confirmation | 🗄️ SQLite insert | `interventions` record created | DB |
| Intervention history | `sections.py:751` | `GET /interventions` | `socioacad_support.db` | 🗄️ SQLite query | Past interventions per student | DB |
| Update intervention status | `sections.py:751` | `PATCH /interventions/{id}` | Form input | 🗄️ SQLite update | Status: `Open → In Progress → Closed` | DB |

---

### Page 8 — Academic Analytics (`render_academic_analytics` · `sections.py:799`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Assessment score distribution | `sections.py:799` | `score_students_live()` | `master_student_features.csv` | 👁️ Plotly histogram | Score distribution chart | Visualization |
| VLE engagement heatmap | `sections.py:799` | Local render | Weekly sequence data | 👁️ Plotly heatmap | Weekly VLE clicks per student | Visualization |
| SPSVI score trend | `sections.py:799` | Local render | `spsvi_score`, `late_term_spsvi_delta` columns | 📊 Plotly line chart | SPSVI over time by student persona | Statistical |
| Module/cohort comparison | `sections.py:799` | Local group-by | `code_module`, `code_presentation` | 📊 Pandas group stats | Mean risk/scores per module | Statistical |

---

### Page 9 — Model Laboratory (`render_model_laboratory` · `sections.py:841`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Model comparison table | `sections.py:841` | `GET /models/comparison` | `models/releases/v1.1.0/manifest.json`, `reports/metrics/model_comparison.csv` | 👁️ Render manifests + CSV | 22-model accuracy/AUC/F1 table | Visualization |
| Holdout metrics viewer | `sections.py:841` | `GET /models/metrics` | `manifest.json` holdout_metrics | 👁️ Render JSON | Confusion matrix, precision/recall per model | Visualization |
| Ablation study viewer | `sections.py:841` | Local file read | `reports/metrics/ablation_study.csv` | 👁️ Plotly bar chart | Ablation across feature groups | Visualization |
| Training status | `sections.py:841` | `GET /training/status` | `reports/experiments/registry.csv` | 🗄️ CSV read | Experiment registry, latest release | Visualization |

---

### Page 10 — Explainability (`render_explainability` · `sections.py:899`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Global SHAP importance chart | `sections.py:899` | `GET /explain/importance` | `shap_background.npy` + model | 🤖 SHAP TreeExplainer | Top-20 feature importance bar chart | ML |
| Individual SHAP waterfall | `sections.py:899` | `POST /explain/predict` | Student features | 🤖 SHAP TreeExplainer | Positive/negative factor breakdown | ML |
| SHAP CSV from report | `sections.py:899` | Local file read | `reports/metrics/shap_global_importance.csv` | 👁️ Render CSV | Tabular SHAP values | Visualization |
| Fairness subgroup report | `sections.py:899` | `GET /fairness/audit` | `fairness_mitigation_study.json` | 📊 Pre-computed study | TPR/FPR by gender, age, IMD, disability | Statistical |

---

### Page 11 — Reports (`render_reports` · `sections.py:947`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Cohort report export (CSV) | `sections.py:947` | `generate_csv_bytes()` | Scored cohort DataFrame | 📋 Sanitised pandas-to-CSV | Downloadable `.csv` | Rule-based |
| Cohort report export (Excel) | `sections.py:947` | `generate_excel_bytes()` | Scored cohort DataFrame | 📋 openpyxl writer | Downloadable `.xlsx` | Rule-based |
| Cohort report export (PDF) | `sections.py:947` | `generate_pdf_bytes()` | Scored cohort DataFrame | 📋 fpdf2 layout | Downloadable `.pdf` | Rule-based |
| Ethics report viewer | `sections.py:947` | Local file read | `reports/ethics_and_consent_report.md` | 👁️ Markdown render | Rendered ethics document | Visualization |
| Legacy archive manifest | `sections.py:947` | `get_legacy_archive_manifest()` | `data/archive/legacy_v1/PROVENANCE_MANIFEST.json` | 👁️ JSON render | Data provenance metadata | Visualization |

---

### Page 12 — Data Management (`render_data_management` · `sections.py:1045`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Dataset summary stats | `sections.py:1045` | `load_all_datasets()` | `master_student_features.csv` | 📊 Pandas describe() | Row count, missing values, feature stats | Statistical |
| Audit log viewer | `sections.py:1045` | `SupportDatabase.list_audit_logs()` | `audit_log` table | 🗄️ SQLite query | Last 50 security events | DB |
| Model release metadata | `sections.py:1045` | Local file read | `models/releases/v1.1.0/manifest.json` | 👁️ JSON render | Version, feature_count, threshold, metrics | Visualization |
| Access: admin only | `security.py:authorize_section()` | — | — | 🔐 Role enforcement | PermissionError if non-admin | Security |

---

### Page 13 — Settings (`render_settings` · `sections.py:1080`)

| Feature | Frontend file | Backend/API | Data source | Algorithm/model | Output | Type |
|---|---|---|---|---|---|---|
| Notification preferences | `sections.py:1080` | `GET/PUT /alerts/preferences` | `notification_preferences` table | 🗄️ SQLite | Email toggle, severity filter, digest frequency | DB |
| Session info display | `sections.py:1080` | Local session state | Streamlit session | 🔐 Show username, role, session start | Read-only display | Security |

---

## Cross-Cutting Infrastructure

| Feature | File(s) | Type | Notes |
|---|---|---|---|
| JWT authentication | `src/api/auth.py`, `src/dashboard/security.py` | 🔐 Security | HMAC-SHA256 JWT, 1-hour TTL |
| PBKDF2 password hashing | `src/api/auth.py` | 🔐 Security | 260,000 iterations, 16-byte salt |
| CORS protection | `src/api/main.py` middleware | 🔐 Security | Origin whitelist from env var |
| Request size limit | `src/api/main.py` middleware | 🔐 Security | 2 MB body limit |
| SPSVI score computation | `src/features/spsvi.py` | 📊 Statistical | Weighted combination of sentiment + VLE + social indicators |
| NetworkX graph features | `src/features/network_features.py` | 📊 Statistical | Degree/betweenness centrality, PageRank, clustering coefficient |
| VADER sentiment | `src/features/sentiment_analyzer.py` | 📊 Statistical | polarity, posting_frequency, neg/pos ratios |
| 12-week sequence tensors | `src/features/sequence_builder.py` | 📊 Statistical | Input to TEA-GRU (not used in serving v1.1.0) |
| Risk threshold calibration | `src/explain/risk_engine.py` | 📊 Statistical | Precision/recall trade-off at multiple thresholds |
| Plotly chart theming | `src/dashboard/theme.py` | 👁️ Visualization | Colour palette, axis style |
| Structured logging | `src/utils/logger.py` | 📋 Rule-based | JSON-formatted logs with module tagging |
