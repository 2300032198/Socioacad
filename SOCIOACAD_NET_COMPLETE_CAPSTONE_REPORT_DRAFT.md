# SOCIOACAD-NET: A CLUSTER-AWARE, ATTENTION-FUSION ENSEMBLE FOR PREDICTING STUDENT ACADEMIC PERFORMANCE FROM DIGITAL AND SOCIAL MEDIA BEHAVIOUR

---

## FRONT MATTER

### Title Page
- **Project Title:** SocioAcad-Net: A Cluster-Aware, Attention-Fusion Ensemble for Predicting Student Academic Performance from Digital and Social Media Behaviour
- **Degree:** Bachelor of Technology (B.Tech) `[AWAITING INSTITUTIONAL VERIFICATION]`
- **University / Institution:** `[AWAITING INSTITUTIONAL VERIFICATION]`
- **Department:** `[AWAITING INSTITUTIONAL VERIFICATION]`
- **Student Name(s) & Roll Number(s):** `[AWAITING STUDENT DETAILS]`
- **Supervisor Name & Designation:** `[AWAITING SUPERVISOR DETAILS]`
- **Academic Year:** 2026 `[AWAITING INSTITUTIONAL VERIFICATION]`

### Certificate Template
> `[AWAITING INSTITUTIONAL CERTIFICATE TEMPLATE]`  
> This is to certify that the capstone project report entitled **"SocioAcad-Net: A Cluster-Aware, Attention-Fusion Ensemble for Predicting Student Academic Performance from Digital and Social Media Behaviour"** submitted by `[AWAITING STUDENT DETAILS]` in partial fulfillment of the requirements for the award of the degree of Bachelor of Technology (`[AWAITING INSTITUTIONAL VERIFICATION]`) is a bona fide record of work carried out under my supervision.  
> **Supervisor Signature:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ | **Head of Department:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

### Declaration
I/We hereby declare that this capstone project report is an authentic record of original work conducted using verified repository code, canonical Open University Learning Analytics Dataset (OULAD v2.4.1) records, and reproducible experimental outputs. Where synthetic data (`v1.1.0`) or offline research releases (`v1.2.0`) are discussed, their provenance and limitations are explicitly distinguished.

### Acknowledgements
I/We express sincere gratitude to the project supervisor, faculty reviewers, and the Open University Learning Analytics team (Kuzilek et al., 2017) for making the canonical OULAD dataset publicly available for reproducible educational data mining research.

### Abstract
Early identification of students at risk of academic failure or withdrawal is central to proactive educational intervention. **SocioAcad-Net** addresses this challenge through a dual-track architecture: (1) an initial **`v1.1.0`** production prototype integrating Density-Based Persona Clustering (DBPC), a Temporal Engagement Attention GRU (TEA-GRU), and a Cluster-Conditioned Stacking Ensemble (CCSE) served via FastAPI and Streamlit on a `n=1,200` synthetic multimodal benchmark; and (2) a scientifically rigorous, leakage-free, demographic-free **`v1.2.0`** canonical research benchmark evaluated on the UCI #349 Open University Learning Analytics Dataset (OULAD v2.4.1, `32,593` enrollments; `10,655,280` Virtual Learning Environment records). Across multi-horizon early-warning cutoffs (`Day 28`, `Day 56`, `Day 84`), pre-cutoff withdrawals (`date_unregistration <= T_cut`) are excluded from primary cohorts and analyzed separately. Using `StratifiedGroupKFold(groups=id_student)` (Track A) and chronological `2013B+2013J -> 2014B -> 2014J` validation (Track B), `CatBoostClassifier` with Isotonic out-of-fold calibration (`threshold = 0.36`) achieves Day 56 Track A holdout `ROC-AUC = 0.8293` (`95%` student-clustered CI: `[0.8180, 0.8393]`), `PR-AUC = 0.8006`, `F1 = 0.7095`, `Brier = 0.1616`, and Track B `2014J` student-disjoint `ROC-AUC = 0.7992` (`0.8223` on cold-start module `CCC`). Post-hoc TreeSHAP identifies assessment performance and recency-weighted VLE engagement as primary drivers, while subgroup fairness analysis (`n = 5,305`, zero PII) demonstrates that observed parity gaps stem from base-rate shifts and small-subgroup sampling uncertainty (`n = 49`, `n = 52`) rather than causal demographic bias.

**Keywords:** Educational Data Mining, Early Academic Risk Prediction, OULAD, Leakage Prevention, CatBoost, Explainable AI, SHAP, Algorithmic Fairness.

### Table of Contents
- Front Matter (Title Page, Certificate, Declaration, Acknowledgements, Abstract, TOC, Lists, Abbreviations)
- Chapter 1: Introduction
- Chapter 2: Literature Review
- Chapter 3: Research Objectives and Contributions
- Chapter 4: Dataset and Data Provenance
- Chapter 5: Proposed Methodology
- Chapter 6: System Architecture and Design
- Chapter 7: Experimental Setup and Model Development
- Chapter 8: Results and Performance Evaluation
- Chapter 9: Explainability and Fairness
- Chapter 10: Implementation and Testing
- Chapter 11: Discussion and Limitations
- Chapter 12: Conclusion and Future Work
- Back Matter (References & Appendices A–F)

### List of Figures
- `fig1_day56_roc_pr_curves.png` — Day 56 Track A Holdout ROC & Precision-Recall Curves (`n=5,305`)
- `fig2_day56_calibration_curve.png` — Day 56 Calibration Reliability Diagram & Predicted Risk Distribution
- `fig3_day56_global_shap_top15.png` — Day 56 `v1.2.0` Global SHAP Importance (Top 15 Academic+VLE Features)
- `fig4_day56_fairness_gaps.png` — Day 56 Post-Hoc Subgroup Fairness Gaps Across 6 Protected Attributes

### List of Tables
- Table 1 (`table1_track_a_4model_ablation.csv`): Track A 5-Fold OOF 4-Model Ablation (`T28`, `T56`, `T84`)
- Table 2 (`table2_multi_horizon_catboost_summary.csv`): Multi-Horizon `CatBoost` Holdout & Track B Summary
- Table 3 (`table3_disaggregated_outcomes.csv`): Disaggregated Outcomes (`Fail`, `Withdrawn`, `Pass`, `Distinction`)
- Table 4 (`table4_subgroup_fairness_summary.csv`): Day 56 Subgroup Fairness Summary (`6` Attributes, `n=5,305`)
- Table 5 (`table5_fairness_threshold_sensitivity.csv`): Post-Hoc Global Threshold Sensitivity (`0.25`–`0.50`)

### List of Abbreviations
- **AUC / ROC-AUC:** Area Under the Receiver Operating Characteristic Curve
- **PR-AUC:** Area Under the Precision-Recall Curve
- **CCSE:** Cluster-Conditioned Stacking Ensemble (`v1.1.0`)
- **DBPC:** Density-Based Persona Clustering (`v1.1.0`)
- **ECE:** Expected Calibration Error
- **EDM:** Educational Data Mining
- **FPR / TPR:** False Positive Rate / True Positive Rate
- **OOF:** Out-of-Fold
- **OULAD:** Open University Learning Analytics Dataset
- **SHAP:** SHapley Additive exPlanations
- **SPSVI:** Social-Psychological Stress & Volatility Index (`v1.1.0` synthetic)
- **TEA-GRU:** Temporal Engagement Attention Gated Recurrent Unit (`v1.1.0`)
- **VLE:** Virtual Learning Environment

---

## CHAPTER 1 — INTRODUCTION

1. **Background & Motivation:** Higher-education institutions face persistent student attrition and late academic failure, often detected only after summative examinations. Learning Management Systems (LMS) and Virtual Learning Environments (VLEs) log granular clickstream and formative assessment trajectories that enable early academic-risk identification weeks before course completion (Romero & Ventura, 2020).
2. **Digital and Social Media Behavioural Signals:** While SocioAcad-Net originally proposed combining VLE clickstreams with student social-media sentiment and peer-interaction graphs (`v1.1.0` prototype), empirical auditing confirmed that public canonical benchmarks such as OULAD v2.4.1 provide academic and VLE interactions without real social media posts. Consequently, rigorous research validation requires separating the `v1.1.0` synthetic multimodal prototype from the `v1.2.0` canonical Academic+VLE benchmark.
3. **Problem Statement:** Standard academic-risk pipelines frequently suffer from three validity threats: (i) *post-cutoff temporal leakage* (including clicks or submissions after prediction horizon `T_cut`), (ii) *student-level data leakage* across multi-enrollment cross-validation folds, and (iii) *pre-cutoff withdrawal inflation* (scoring students who already unregistered before `T_cut`).
4. **Research Objectives & Questions:**
   - **RQ1:** How accurately can demographic-free Academic+VLE features predict `Fail` and post-cutoff `Withdrawn` outcomes across early horizons (`T28`, `T56`, `T84`)?
   - **RQ2:** How well does a student-grouped model generalize chronologically (`2013 -> 2014`) and to an unseen cold-start module (`CCC`)?
   - **RQ3:** What Academic vs VLE signals drive predictions under TreeSHAP, and what post-hoc fairness disparities arise across protected attributes when demographics are excluded from training?
5. **Scope & Contributions:** Delivers both a hardened FastAPI/Streamlit serving prototype (`v1.1.0`, `43` baseline tests) and a fully reproducible, leakage-free OULAD Tier-1 research pipeline (`v1.2.0`, `65` total tests).

---

## CHAPTER 2 — LITERATURE REVIEW

1. **Educational Data Mining & Learning Analytics:** Romero & Ventura (2020) synthesize EDM methods for early dropout and performance prediction using LMS logs and formative assessment scores. Kuzilek et al. (2017) introduced OULAD (`32,593` student-course records across `7` relational tables), establishing a standard benchmark for VLE-based early warning.
2. **Gradient Boosted & Ensemble Approaches:** Gradient Boosted Decision Trees—XGBoost (Chen & Guestrin, 2016), LightGBM (Ke et al., 2017), and CatBoost (Prokhorenkova et al., 2018)—consistently excel on heterogeneous tabular educational features. Probability calibration via Platt scaling (Platt, 1999) and Isotonic Regression (Zadrozny & Elkan, 2002) converts raw scores into well-calibrated risk probabilities.
3. **Cluster-Aware & Attention-Based Modelling:** Density-based clustering (DBSCAN; Ester et al., 1996) supports behavioral persona stratification (`v1.1.0` DBPC), while attention mechanisms (Vaswani et al., 2017) weight salient temporal engagement windows (`v1.1.0` TEA-GRU).
4. **Explainable AI & Algorithmic Fairness:** TreeSHAP (Lundberg & Lee, 2017) enables exact, consistent local and global feature attributions. Hardt et al. (2016) and Barocas et al. (2019) formalize Equalized Odds (TPR/FPR parity) and demographic parity, highlighting that removing protected attributes ("fairness through unawareness") does not automatically eliminate subgroup disparities when base rates or proxy behaviors differ.
5. **Identified Research Gaps:** Prior studies frequently omit student-grouped CV (`StratifiedGroupKFold`), fail to separate pre-cutoff withdrawals, or rely on synthetic social features without canonical OULAD validation.

---

## CHAPTER 3 — RESEARCH OBJECTIVES AND CONTRIBUTIONS

- **Demonstrated Contributions (`v1.2.0` Canonical OULAD):**
  1. Chunked streaming (`10,655,280` VLE rows), cutoff-strict (`T28`/`T56`/`T84`) canonical ETL isolating pre-cutoff withdrawals (`OD-02`) and protected demographics (`OD-04`).
  2. Dual-Track evaluation combining 5-fold `StratifiedGroupKFold(groups=id_student)` (Track A) and chronological `2013B+2013J -> 2014B -> 2014J` with student-disjoint and `CCC` cold-start splits (Track B).
  3. Calibrated multi-horizon `CatBoostClassifier` achieving `0.8293` Day 56 ROC-AUC (`95%` CI `[0.8180, 0.8393]`) with disaggregated `Fail` (`78.34%`) and post-cutoff `Withdrawn` (`74.79%`) recall.
  4. Reproducible post-hoc fairness (`n=5,305`, `0` PII), 49-feature TreeSHAP, and threshold sensitivity analysis (`P5-S2A`, `P5-S3`).
- **Prototype / Unvalidated Contributions (`v1.1.0` Synthetic):**
  - DBPC clustering, TEA-GRU attention, and CCSE meta-ensemble (`src/clustering/`, `src/attention/`, `src/ensemble/ccse_meta.py`) are implemented and tested on the `n=1,200` synthetic dataset, **not** validated on real social media data.

---

## CHAPTER 4 — DATASET AND DATA PROVENANCE

- **Canonical Dataset (`v1.2.0`):** UCI #349 OULAD v2.4.1 (`7` CSVs in `data/oulad_canonical/`, `"?"` missing sentinel): `studentInfo.csv` (`32,593` rows), `studentRegistration.csv` (`32,593`), `courses.csv` (`22`), `assessments.csv` (`206`), `studentAssessment.csv` (`173,912`), `vle.csv` (`6,364`), `studentVle.csv` (`10,655,280` rows, `433` MB).
- **Pre-Cutoff & Primary Cohort Partitioning (`OD-02`):**
  - `T28`: `27,538` primary + `5,055` pre-cutoff withdrawn (`44.13%` primary at-risk)
  - `T56` (Primary): `26,522` primary + `6,071` pre-cutoff withdrawn (`41.99%` primary at-risk)
  - `T84`: `25,724` primary + `6,869` pre-cutoff withdrawn (`40.19%` primary at-risk)
- **Target (`OD-03`):** Binary `is_at_risk = 1` (`Fail` or post-cutoff `Withdrawn`) vs `0` (`Pass` or `Distinction`), with `final_result` retained strictly as an audit column.
- **Privacy & Demographic Isolation (`OD-04`):** `gender`, `region`, `highest_education`, `imd_band`, `age_band`, and `disability` are stored exclusively in `fairness_metadata.parquet` (`32,593` rows) and excluded from all feature tables. Legacy synthetic archives remain quarantined in `data/archive/legacy_v1/` (`.gitignore` line 10).
- **Reproducibility:** Bit-for-bit SHA-256 identity verified across repeated runs of `oulad_canonical_etl.py` and `oulad_tier1_pipeline.py` (`etl_manifest.json`, `tier1_feature_manifest.json`).

---

## CHAPTER 5 — PROPOSED METHODOLOGY

1. **Overall Workflow:** Raw OULAD CSVs -> Cutoff-safe chunked ETL (`S2`) -> Deterministic row-local Tier-1 feature engineering + train-only `ColumnTransformer` (`S3`) -> 5-fold `StratifiedGroupKFold` & Chronological Trainer + OOF calibration (`S4`) -> Post-hoc Fairness & TreeSHAP (`S5`) -> Publication Synthesis & Threshold Sensitivity (`P5-S2A`, `P5-S3`).
2. **Tier-1 Feature Engineering (`49` cols Track A / `48` cols Track B):**
   - `32` base Academic+VLE numeric features + `10` deterministic row-local derived features (`log_total_vle_clicks`, `recent_14d_click_share`, `recent_7d_click_share`, `vle_consistency_rate`, `score_range`, `clicks_per_credit`, `academic_vle_engagement_index`, `forum_to_content_ratio`, `quiz_to_total_ratio`, `is_october_intake`) with `+ 1.0` / `np.maximum(..., 1.0)` denominator-zero guards.
   - Train-only `SimpleImputer(strategy="median")` + `StandardScaler()` + `OneHotEncoder(handle_unknown="ignore")` on `code_module` (handling cold-start module `CCC` in `2014` as an all-zero OHE vector).
3. **Cluster-Aware & Attention-Fusion Design (`v1.1.0` Prototype Only):** `src/clustering/` (DBPC) and `src/attention/` (TEA-GRU) operate on the `v1.1.0` synthetic multimodal schema and are explicitly separated from `v1.2.0`.

---

## CHAPTER 6 — SYSTEM ARCHITECTURE AND DESIGN

- **Production Serving (`v1.1.0`, `models/releases/latest.txt == v1.1.0`):** FastAPI backend (`src/api/main.py`, `auth.py`, `schemas.py`) + Streamlit dashboard (`src/dashboard/app.py`, `security.py`, `sections.py`) + SQLite support tracker (`src/explain/database.py`), hardened with RBAC and PII/legacy-risk stripping (Phase 7.5.2A–C.1).
- **Offline Canonical Research Stack (`v1.2.0`, `OFFLINE_RESEARCH_ONLY`):**
  - `src/ingestion/oulad_canonical_etl.py` -> `data/processed/oulad_canonical/*.parquet`
  - `src/features/oulad_tier1_pipeline.py` -> `tier1_features_t{28,56,84}.parquet`
  - `src/ensemble/oulad_tier1_trainer.py` -> `models/releases/v1.2.0/*` & `reports/oulad_v1_2_0/*`
  - `src/explain/oulad_fairness_shap_audit.py` & `oulad_fairness_mitigation_study.py`
  - `src/reports/oulad_publication_synthesis.py` -> `reports/oulad_v1_2_0_publication/*`

---

## CHAPTER 7 — EXPERIMENTAL SETUP AND MODEL DEVELOPMENT

- **Environment:** Python 3.9.6 (`.venv_mac`), `catboost==1.2.10`, `lightgbm==4.6.0`, `xgboost`, `scikit-learn`, `shap`, `RANDOM_STATE=42`, single-threaded (`n_jobs=1`/`thread_count=1`, `OMP_NUM_THREADS=1`).
- **Four Candidate Models (`OD-01` `T28`/`T56`/`T84`):** Logistic Regression (`C=1.0`), LightGBM (`250` trees, `lr=0.05`), XGBoost (`250` trees, `max_depth=5`, `lr=0.05`), CatBoost (`250` iterations, `depth=6`, `lr=0.05`).
- **Dual-Track Validation (`OD-05`):**
  - **Track A:** `80/20` student-grouped outer split (`n_test=5,305` at `T56`) + 5-fold `StratifiedGroupKFold(groups=id_student)` inner CV; OOF Isotonic calibration (`threshold=0.36` at `T56`).
  - **Track B:** Chronological `2013B+2013J` (`11,430` at `T56`) -> `2014B` (`6,213` full / `5,634` disjoint) -> `2014J` (`8,879` full / `7,699` disjoint) evaluated for `CatBoost` only (`P5-S2B` 4-model Track B ablation remains conditional).

---

## CHAPTER 8 — RESULTS AND PERFORMANCE EVALUATION

### 8.1 Track A 5-Fold OOF Four-Model Ablation (`table1_track_a_4model_ablation.csv`)
- **Day 28 (`n_oof=22,030`):** LR `0.7657`, LGBM `0.7775`, XGB `0.7803`, **CatBoost `0.7816`** (Brier `0.1861`).
- **Day 56 (`n_oof=21,217`):** LR `0.8201`, LGBM `0.8282`, XGB `0.8306`, **CatBoost `0.8316`** (PR-AUC `0.8110`, Brier `0.1604`, ECE `0.0053`).
- **Day 84 (`n_oof=20,579`):** LR `0.8435`, LGBM `0.8524`, XGB `0.8549`, **CatBoost `0.8557`** (PR-AUC `0.8312`, Brier `0.1459`).

### 8.2 Multi-Horizon `CatBoost` Holdout & Track B (`table2_multi_horizon_catboost_summary.csv`)
- **T28:** Track A AUC `0.7879` (`95%` CI `[0.7759, 0.8003]`), PR-AUC `0.7646`, Brier `0.1824` | Track B `2014J_disjoint` AUC `0.7318` (`CCC` `0.7878`, known `0.7250`).
- **T56 (Primary):** Track A AUC `0.8293` (`95%` CI `[0.8180, 0.8393]`), PR-AUC `0.8006`, F1 `0.7095`, Brier `0.1616` | Track B `2014B_disjoint` `0.8100`, `2014J_disjoint` `0.7992` (`CCC` `0.8223`, known `0.7935`).
- **T84:** Track A AUC `0.8540` (`95%` CI `[0.8429, 0.8633]`), PR-AUC `0.8227`, F1 `0.7343`, Brier `0.1464` | Track B `2014J_disjoint` `0.8124` (`CCC` `0.8395`, known `0.8075`).

### 8.3 Disaggregated Outcomes & Pre-Cutoff Sensitivity (`table3_disaggregated_outcomes.csv`)
- At Day 56 (`threshold=0.36`): `Fail` (`n=1,399`) flagged `78.34%`; post-cutoff `Withdrawn` (`n=829`) flagged `74.79%`; `Pass` (`n=2,457`) flagged `34.15%`; `Distinction` (`n=620`) flagged `8.71%`. Pre-cutoff withdrawals (`6,071` rows) are flagged at `99.29%` in sensitivity analysis.
- Curves and reliability diagrams are provided in `fig1_day56_roc_pr_curves.png` and `fig2_day56_calibration_curve.png`.

---

## CHAPTER 9 — EXPLAINABILITY AND FAIRNESS

1. **Global TreeSHAP (`49` Academic+VLE features, `0` demographics, `fig3`):** Top drivers at Day 56 are `num__mean_assessment_score` (`0.2897`), `cat__code_module_FFF` (`0.2631`), `num__assessments_submitted_count` (`0.2568`), `num__avg_submission_delay` (`0.2181`), and `num__recent_14d_click_share` (`0.2146`).
2. **Post-Hoc Subgroup Fairness (`n=5,305`, `0` PII, `table4`, `fig4`):**
   - `gender` (`2`, `min_n=2,393`): `max_tpr_gap=0.0875`, `max_fpr_gap=0.0087`, `max_dp_gap=0.0410`.
   - `disability` (`2`, `min_n=527`): `max_tpr_gap=0.0292`, `max_fpr_gap=0.0834`, `max_dp_gap=0.1134`.
   - `age_band` (`3`, `min_n=40`): `max_tpr_gap=0.0850`, `max_fpr_gap=0.1024`, `max_dp_gap=0.0921`.
   - `imd_band` (`11`, `"Missing"` `n=227`): `max_tpr_gap=0.0791`, `max_fpr_gap=0.1109`, `max_dp_gap=0.1893`.
   - `region` (`13`, `min_n=232`): `max_tpr_gap=0.1312`, `max_fpr_gap=0.1443`, `max_dp_gap=0.1342`.
   - `highest_education` (`5`, `min_n=49`): `max_tpr_gap=0.2199`, `max_fpr_gap=0.1895`, `max_dp_gap=0.1888`.
3. **Uncertainty & Threshold Sensitivity (`table5`):** `No Formal quals` (`n=52`, `pos_rate=0.7115`, `TPR=0.8108 [0.6525, 0.9111]`) and `Post Graduate Qualification` (`n=49`, `pos_rate=0.4490`, `TPR=0.5909 [0.3954, 0.7967]`) show `~26–40` pp CI widths. Raising threshold from `0.36` to `0.45` halves `region_max_tpr_gap` (`0.1312 -> 0.0639`) but widens `highest_education_max_tpr_gap` (`0.2199 -> 0.2838`). These are observational disparities driven by base-rate shifts and small-`n` variance, not causal demographic bias.

---

## CHAPTER 10 — IMPLEMENTATION AND TESTING

- **Modular Organization:** Clean separation across `src/ingestion/`, `src/features/`, `src/ensemble/`, `src/explain/`, `src/reports/`, `src/api/`, and `src/dashboard/`.
- **Verification & Regression:** `61/61` tests passed across `16` modules at Phase 7.5.4 S6 closure (`51.79s`, `OMP_NUM_THREADS=1`), plus `2/2` P5-S2A tests and `2/2` P5-S3 tests (`65` total tests verified across `18` modules).
- **Release Management:** `v1.1.0` remains active (`models/releases/latest.txt == v1.1.0`) while `v1.2.0` is `OFFLINE_RESEARCH_ONLY` with exact SHA-256 inference parity (`atol=1e-7`).

---

## CHAPTER 11 — DISCUSSION AND LIMITATIONS

- **Title vs Empirical Scope:** Social-media sentiment (`SPSVI`), DBPC clustering, and TEA-GRU attention are demonstrated on `v1.1.0` synthetic data (`n=1,200`), whereas `v1.2.0` (`n=32,593` OULAD) validates Academic+VLE features only.
- **Chronological Drift:** `2014J_disjoint` AUC drops `~0.030` vs Track A at `T56` (`0.7992` vs `0.8293`) and `~0.056` at `T28` (`0.7318` vs `0.7879`).
- **Other Threats to Validity:** Single-institution UK distance-learning context (OULAD), observational confounding in `highest_education`/`imd_band`, `T56`-only per-row holdout predictions persisted, and macOS `OMP_NUM_THREADS=1` requirement.

---

## CHAPTER 12 — CONCLUSION AND FUTURE WORK

SocioAcad-Net establishes a reproducible, leakage-free canonical OULAD early-warning benchmark (`v1.2.0`, Day 56 AUC `0.8293`) alongside its hardened `v1.1.0` multimodal prototype. **Explicit Deferred/Conditional Status:** `P5-S1` (**DEFERRED**), `P5-S2B` (**CONDITIONAL** — Track B 4-model ablation & `T28`/`T84` curves), `P5-S4` (**DEFERRED** — dual-release serving), and `OD-07` (**DEFERRED** — Git commit checkpoint).

---

## BACK MATTER

### References
1. Barocas, S., Hardt, M., & Narayanan, A. (2019). *Fairness and Machine Learning: Limitations and Opportunities*. fairmlbook.org.
2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of KDD*, 785–794.
3. Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise (DBSCAN). *Proceedings of KDD*, 226–231.
4. Hardt, M., Price, E., & Srebro, N. (2016). Equality of Opportunity in Supervised Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 29.
5. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
6. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171.
7. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions (SHAP). *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
8. Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 61–74.
9. Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *Advances in Neural Information Processing Systems (NeurIPS)*, 31.
10. Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. *WIREs Data Mining and Knowledge Discovery*, 10(3), e1355.
11. Vaswani, A., et al. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
12. Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of KDD*, 694–699.

### Appendices
- **Appendix A (Experimental Tables):** `reports/oulad_v1_2_0_publication/tables/table{1..5}_*.csv` & `.tex`
- **Appendix B (Publication Figures):** `reports/oulad_v1_2_0_publication/figures/fig{1..4}_*.png`
- **Appendix C (Evidence Provenance):** `data/processed/oulad_canonical/{etl_manifest.json, tier1_feature_manifest.json}`, `models/releases/v1.2.0/manifest.json`, `reports/oulad_v1_2_0_publication/publication_manifest.json`
- **Appendix D (Test & Verification Summary):** `61/61` S1–S6 + `2/2` P5-S2A + `2/2` P5-S3 tests passing (`OMP_NUM_THREADS=1`)
- **Appendix E (Research Limitations):** Synthetic vs canonical split, Track B `CatBoost`-only scope, small-`n` subgroup CIs
- **Appendix F (Supplementary Documentation):** Phase 7.5.4 & 7.5.5 completion and independent audit reports
