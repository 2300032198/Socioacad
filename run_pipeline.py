import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils.logger import setup_logger, load_config
from src.ingestion.etl import run_etl_pipeline
from src.clustering.dbpc import DigitalBehaviourPersonaClusterer
from src.features.sequence_builder import build_student_sequence_tensors
from src.attention.trainer import train_tea_model
from src.ensemble.base_learners import BaseLearnerSuite
from src.ensemble.ccse_meta import ClusterConditionedStackingEnsemble
from src.ensemble.baselines import run_ablation_study
from src.explain.shap_explainer import SocioAcadSHAPExplainer
from src.explain.alerting import generate_student_alert_summary

logger = setup_logger("Master_Pipeline")

def main():
    logger.info("=" * 70)
    logger.info("       STARTING SOCIOACAD-NET END-TO-END PIPELINE       ")
    logger.info("=" * 70)
    
    config = load_config("configs/config.yaml")
    seed = config["project"]["random_seed"]
    np.random.seed(seed)
    
    # -------------------------------------------------------------
    # 1. DATASET ACQUISITION & MULTIMODAL CONSOLIDATION (ETL)
    # -------------------------------------------------------------
    logger.info("\n--- STEP 1 & 2: DATASET ACQUISITION & ETL CONSOLIDATION ---")
    etl_res = run_etl_pipeline(
        raw_dir=config["paths"]["raw_data_dir"],
        synth_dir=config["paths"]["synthetic_data_dir"],
        processed_dir=config["paths"]["processed_data_dir"],
        num_students=config["dataset"]["num_students"],
        num_weeks=config["dataset"]["num_weeks"],
        random_seed=seed
    )
    master_df = etl_res["master_features"]
    weekly_df = etl_res["weekly_sequences"]
    
    # LEAKAGE GUARD: strip latent_risk from in-memory DataFrame immediately
    # so it can NEVER be accidentally used as a training feature downstream.
    if "latent_risk" in master_df.columns:
        master_df = master_df.drop(columns=["latent_risk"])
        logger.info("[LEAKAGE GUARD] Dropped 'latent_risk' from in-memory master_df.")
    
    # -------------------------------------------------------------
    # 2. DIGITAL BEHAVIOUR PERSONA CLUSTERING (DBPC)
    # -------------------------------------------------------------
    logger.info("\n--- STEP 4: DIGITAL BEHAVIOUR PERSONA CLUSTERING (DBPC) ---")
    clusterer = DigitalBehaviourPersonaClusterer(
        features=config["clustering"]["features"],
        n_clusters=config["clustering"]["n_clusters"],
        random_state=seed
    )
    clusterer.fit_and_compare(master_df)
    
    cluster_ids, persona_labels = clusterer.predict(master_df)
    master_df["cluster_id"] = cluster_ids
    master_df["persona"] = persona_labels
    clusterer.save(config["paths"]["models_dir"] + "/clustering")
    
    # Save updated master table with persona labels
    master_df.to_csv("data/processed/master_student_features.csv", index=False)
    logger.info(f"Persona breakdown:\n{master_df['persona'].value_counts()}")
    
    # -------------------------------------------------------------
    # 3. TEMPORAL ENGAGEMENT ATTENTION (TEA) MODULE
    # -------------------------------------------------------------
    logger.info("\n--- STEP 5: TEMPORAL ENGAGEMENT ATTENTION (TEA GRU) ---")
    student_ids = master_df["id_student"].values
    y_labels = master_df["is_at_risk"].values
    
    X_seq, _ = build_student_sequence_tensors(
        weekly_df=weekly_df,
        student_ids=student_ids,
        seq_len=config["tea_model"]["seq_len"]
    )
    
    tea_res = train_tea_model(
        X_seq=X_seq,
        y_labels=y_labels,
        student_ids=student_ids,
        input_dim=config["tea_model"]["input_dim"],
        hidden_dim=config["tea_model"]["hidden_dim"],
        num_layers=config["tea_model"]["num_layers"],
        dropout=config["tea_model"]["dropout"],
        learning_rate=config["tea_model"]["learning_rate"],
        batch_size=config["tea_model"]["batch_size"],
        num_epochs=config["tea_model"]["num_epochs"],
        save_dir=config["paths"]["models_dir"] + "/tea"
    )
    emb_df = tea_res["embeddings_df"]
    
    # Merge TEA embeddings into master features
    merged_features = master_df.merge(emb_df.drop(columns=["tea_aux_risk_prob"]), on="id_student", how="left")
    
    # -------------------------------------------------------------
    # 4. DATA SPLITTING & TRAIN/TEST PARTITIONING
    # -------------------------------------------------------------
    tabular_cols = [
        "mean_assessment_score", "min_assessment_score", "assessments_taken",
        "total_vle_clicks", "avg_weekly_clicks", "vle_click_std", "vle_late_night_fraction",
        "mean_sentiment", "sentiment_std", "negative_post_ratio", "positive_post_ratio",
        "posting_frequency", "late_night_ratio", "avg_response_latency_hrs", "engagement_diversity",
        "degree_centrality", "betweenness_centrality", "pagerank", "clustering_coefficient",
        "spsvi_score"
    ]
    tea_emb_cols = [c for c in emb_df.columns if c.startswith("tea_emb_")]
    all_feature_cols = tabular_cols + tea_emb_cols
    
    X_all = merged_features[all_feature_cols].fillna(0.0).values
    y_all = merged_features["is_at_risk"].values
    clusters_all = merged_features["cluster_id"].values
    
    # Scale tabular + embedding features
    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all)
    
    # Stratified 80/20 train/test split
    train_idx, test_idx = train_test_split(
        np.arange(len(y_all)), test_size=0.20, random_state=seed, stratify=y_all
    )
    
    X_tr, X_te = X_all_scaled[train_idx], X_all_scaled[test_idx]
    y_tr, y_te = y_all[train_idx], y_all[test_idx]
    c_tr, c_te = clusters_all[train_idx], clusters_all[test_idx]
    
    X_seq_tr, X_seq_te = X_seq[train_idx], X_seq[test_idx]
    tea_probs_te = emb_df.loc[test_idx, "tea_aux_risk_prob"].values
    
    # Event week for lead time evaluation (e.g. week 10 or 12)
    event_weeks_te = np.random.choice([10, 11, 12], size=len(test_idx), p=[0.5, 0.3, 0.2])
    
    # -------------------------------------------------------------
    # 5. BASE LEARNERS & CLUSTER-CONDITIONED STACKING (CCSE)
    # -------------------------------------------------------------
    logger.info("\n--- STEP 6: CLUSTER-CONDITIONED STACKING ENSEMBLE (CCSE) ---")
    base_suite = BaseLearnerSuite(random_state=seed, n_splits=config["ensemble"]["cv_folds"])
    oof_probs_tr = base_suite.fit_oof(X_tr, y_tr)
    base_suite.save(config["paths"]["models_dir"] + "/ensemble")
    
    ccse = ClusterConditionedStackingEnsemble(random_state=seed)
    ccse.fit(oof_probs_tr, y_tr, c_tr)
    ccse.save(config["paths"]["models_dir"] + "/ensemble")
    
    # Inference on Test Set
    base_probs_te = base_suite.predict_base_probs(X_te)
    socioacad_probs_te = ccse.predict_proba(base_probs_te, c_te)
    
    # Predict on entire dataset for dashboard triage
    base_probs_all = base_suite.predict_base_probs(X_all_scaled)
    master_df["socioacad_risk_prob"] = ccse.predict_proba(base_probs_all, clusters_all)
    # Strip latent_risk (and also socioacad_risk_prob from cluster_id/persona cols only) before saving
    _cols_to_drop = [c for c in ["latent_risk"] if c in master_df.columns]
    master_df.drop(columns=_cols_to_drop, errors="ignore").to_csv(
        "data/processed/master_student_features.csv", index=False
    )
    logger.info("[LEAKAGE GUARD] Saved master CSV without 'latent_risk'.")
    
    # -------------------------------------------------------------
    # 6. BASELINE BENCHMARKS & ABLATION STUDY
    # -------------------------------------------------------------
    logger.info("\n--- STEP 7: BASELINES & ABLATION STUDY ---")
    # Tabular-only slice for standard ML baselines
    X_tab_tr = X_tr[:, :len(tabular_cols)]
    X_tab_te = X_te[:, :len(tabular_cols)]
    
    ablation_df = run_ablation_study(
        X_tabular_train=X_tab_tr,
        y_train=y_tr,
        X_tabular_test=X_tab_te,
        y_test=y_te,
        X_seq_train=X_seq_tr,
        X_seq_test=X_seq_te,
        clusters_train=c_tr,
        clusters_test=c_te,
        tea_probs_test=tea_probs_te,
        full_socioacad_probs=socioacad_probs_te,
        base_probs_test=base_probs_te,
        base_probs_train=oof_probs_tr,   # <-- FIXED: OOF train probs for valid standard stacking
        event_weeks_test=event_weeks_te,
        num_weeks=config["dataset"]["num_weeks"],
        random_state=seed
    )
    
    logger.info("\n--- ABLATION STUDY RESULTS ---")
    logger.info("\n" + ablation_df.to_string())
    
    # -------------------------------------------------------------
    # 7. SHAP EXPLAINABILITY & ALERTING LAYER
    # -------------------------------------------------------------
    logger.info("\n--- STEP 8: SHAP EXPLAINABILITY & ALERTING LAYER ---")
    shap_explainer = SocioAcadSHAPExplainer(
        model=base_suite.models["rf"],
        feature_names=all_feature_cols
    )
    shap_explainer.fit(X_tr[:100])
    
    # Generate sample alert for high-risk student
    sample_risk_idx = np.where((y_te == 1) & (socioacad_probs_te > 0.75))[0]
    if len(sample_risk_idx) > 0:
        sample_i = sample_risk_idx[0]
        actual_student_id = merged_features.iloc[test_idx[sample_i]]["id_student"]
        explanation = shap_explainer.explain_student(X_te[sample_i], top_k=4)
        
        alert_summary = generate_student_alert_summary(
            student_id=actual_student_id,
            risk_probability=socioacad_probs_te[sample_i],
            persona=merged_features.iloc[test_idx[sample_i]]["persona"],
            top_risk_drivers=explanation["top_risk_drivers"],
            top_protective_factors=explanation["top_protective_factors"]
        )
        logger.info(f"Sample Student Alert:\n{alert_summary['full_narrative']}")
        
    logger.info("=" * 70)
    logger.info("      SOCIOACAD-NET PIPELINE COMPLETED SUCCESSFULLY!    ")
    logger.info("=" * 70)

if __name__ == "__main__":
    main()
