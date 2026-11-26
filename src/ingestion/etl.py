import os
import pandas as pd
import numpy as np
from pathlib import Path

from src.ingestion.oulad_loader import generate_or_load_oulad_data
from src.ingestion.social_layer import generate_or_load_social_layer
from src.features.sentiment_analyzer import extract_student_sentiment_features
from src.features.network_features import extract_networkx_features
from src.features.preprocessor import extract_academic_features
from src.features.spsvi import compute_spsvi_dataframe
from src.utils.logger import setup_logger

logger = setup_logger("ETL_Pipeline")

def run_etl_pipeline(
    raw_dir: str = "data/raw",
    synth_dir: str = "data/synthetic",
    processed_dir: str = "data/processed",
    num_students: int = 1200,
    num_weeks: int = 12,
    random_seed: int = 42
) -> dict:
    """
    Executes the multimodal ETL consolidation pipeline:
    1. Loads / creates OULAD academic records and VLE clickstreams.
    2. Loads / creates social media layer & peer interaction graph.
    3. Computes sentiment, network, academic, and SPSVI metrics.
    4. Joins all sources on common 'id_student' key into master table.
    5. Builds weekly time-series records for TEA sequence module.
    """
    logger.info("Starting multimodal ETL pipeline...")
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    
    # 1. OULAD Academic Data
    oulad = generate_or_load_oulad_data(raw_dir=raw_dir, num_students=num_students, num_weeks=num_weeks, random_seed=random_seed)
    student_info = oulad["studentInfo"]
    student_assess = oulad["studentAssessment"]
    student_vle = oulad["studentVle"]
    logger.info(f"Loaded {len(student_info)} student records from OULAD.")
    
    # 2. Social Media & Interaction Layer
    social_data = generate_or_load_social_layer(
        student_ids=student_info["id_student"].tolist(),
        latent_risks=student_info["latent_risk"].tolist(),
        synth_dir=synth_dir,
        num_weeks=num_weeks,
        random_seed=random_seed
    )
    posts_df = social_data["social_posts"]
    peer_graph = social_data["peer_graph"]
    logger.info(f"Loaded {len(posts_df)} social posts and peer graph with {peer_graph.number_of_edges()} edges.")
    
    # 3. Feature Extraction
    academic_df = extract_academic_features(student_info, student_assess, student_vle)
    sentiment_df = extract_student_sentiment_features(posts_df)
    network_df = extract_networkx_features(peer_graph, student_ids=student_info["id_student"].tolist())
    
    # 4. Merge Multimodal Tables
    master_df = academic_df.merge(sentiment_df, on="id_student", how="left")
    master_df = master_df.merge(network_df, on="id_student", how="left")
    
    # Fill defaults for non-posters
    master_df["mean_sentiment"] = master_df["mean_sentiment"].fillna(0.0)
    master_df["sentiment_std"] = master_df["sentiment_std"].fillna(0.0)
    master_df["sentiment_volatility"] = master_df["sentiment_volatility"].fillna(0.0)
    master_df["posting_frequency"] = master_df["posting_frequency"].fillna(0)
    master_df["late_night_ratio"] = master_df["late_night_ratio"].fillna(0.0)
    master_df["avg_response_latency_hrs"] = master_df["avg_response_latency_hrs"].fillna(24.0)
    master_df["engagement_diversity"] = master_df["engagement_diversity"].fillna(0.0)
    
    # 5. Compute SPSVI
    master_df = compute_spsvi_dataframe(master_df)
    
    # Drop legacy risk columns before saving — internal synthetic diagnostic fields
    # must NEVER appear in any downstream feature set or dashboard view.
    cols_to_drop = [c for c in ["latent_risk", "socioacad_risk_prob"] if c in master_df.columns]
    master_export = master_df.drop(columns=cols_to_drop)
    master_path = Path(processed_dir) / "master_student_features.csv"
    master_export.to_csv(master_path, index=False)
    logger.info(f"Master feature table saved to {master_path} with shape {master_export.shape}.")
    if cols_to_drop:
        logger.info(f"[LEAKAGE GUARD] Dropped columns from export: {cols_to_drop}")
    
    # 6. Build Weekly Multi-Feature Longitudinal Sequences (for TEA module)
    weekly_records = []
    
    # Aggregate weekly posts
    weekly_posts = posts_df.groupby(["id_student", "week"]).agg(
        post_count=("sentiment_polarity", "count"),
        mean_weekly_sentiment=("sentiment_polarity", "mean"),
        weekly_late_posts=("is_late_night", "sum")
    ).reset_index()
    
    for sid in student_info["id_student"].unique():
        s_vle = student_vle[student_vle["id_student"] == sid].set_index("week")
        s_posts = weekly_posts[weekly_posts["id_student"] == sid].set_index("week")
        s_assess = student_assess[student_assess["id_student"] == sid].set_index("assessment_week")
        deg = network_df.loc[network_df["id_student"] == sid, "degree_centrality"].values[0] if sid in network_df["id_student"].values else 0.0
        
        last_score = 75.0 # rolling score baseline
        for w in range(1, num_weeks + 1):
            clicks = s_vle.loc[w, "sum_click"] if w in s_vle.index else 0
            late_clicks = s_vle.loc[w, "late_night_clicks"] if w in s_vle.index else 0
            
            p_cnt = s_posts.loc[w, "post_count"] if w in s_posts.index else 0
            p_sent = s_posts.loc[w, "mean_weekly_sentiment"] if w in s_posts.index else 0.0
            
            if w in s_assess.index:
                last_score = s_assess.loc[w, "score"]
                
            # Weekly SPSVI proxy
            w_spsvi = (0.35 * ((1.0 - p_sent) / 2.0)) + (0.35 * (late_clicks / (clicks + 1e-4))) + (0.30 * (1.0 - min(1.0, last_score / 100.0)))
            
            weekly_records.append({
                "id_student": sid,
                "week": w,
                "vle_clicks": float(clicks),
                "assessment_score": float(last_score),
                "forum_posts": float(p_cnt),
                "late_night_clicks": float(late_clicks),
                "spsvi_weekly": round(float(np.clip(w_spsvi, 0.0, 1.0)), 4),
                "peer_centrality": float(deg)
            })
            
    weekly_df = pd.DataFrame(weekly_records)
    weekly_path = Path(processed_dir) / "weekly_student_sequences.csv"
    weekly_df.to_csv(weekly_path, index=False)
    logger.info(f"Weekly sequence dataset saved to {weekly_path} with {len(weekly_df)} total time-steps.")
    
    return {
        "master_features": master_df,
        "weekly_sequences": weekly_df
    }

if __name__ == "__main__":
    run_etl_pipeline()
