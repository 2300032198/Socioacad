from typing import Union, Dict
import numpy as np
import pandas as pd

DEFAULT_SPSVI_WEIGHTS = {
    "w1_sentiment_deficit": 0.30,
    "w2_sentiment_volatility": 0.25,
    "w3_late_night_ratio": 0.25,
    "w4_response_latency": 0.20
}

def compute_spsvi_single(
    mean_sentiment: float,
    sentiment_std: float,
    late_night_ratio: float,
    response_latency_hrs: float,
    weights: Dict[str, float] = None,
    max_latency_ref: float = 48.0
) -> float:
    """
    Computes the Social-Psychological Sentiment & Vulnerability Index (SPSVI) for a single student.
    
    Formula:
      SPSVI = w1 * D_s + w2 * sigma_s + w3 * R_night + w4 * L_resp
      
    where:
      - D_s = (1.0 - mean_sentiment) / 2.0  (Sentiment deficit mapped to [0, 1])
      - sigma_s = clip(sentiment_std, 0.0, 1.0) (Sentiment volatility)
      - R_night = clip(late_night_ratio, 0.0, 1.0) (Late night activity fraction)
      - L_resp = clip(response_latency_hrs / max_latency_ref, 0.0, 1.0) (Normalized latency)
      
    Returns:
      float: SPSVI score bounded in [0.0, 1.0] (higher indicates higher vulnerability).
    """
    if weights is None:
        weights = DEFAULT_SPSVI_WEIGHTS
        
    w1 = weights.get("w1_sentiment_deficit", 0.30)
    w2 = weights.get("w2_sentiment_volatility", 0.25)
    w3 = weights.get("w3_late_night_ratio", 0.25)
    w4 = weights.get("w4_response_latency", 0.20)
    
    # Normalize weights so they sum to 1.0
    total_w = w1 + w2 + w3 + w4
    if total_w > 0:
        w1, w2, w3, w4 = w1 / total_w, w2 / total_w, w3 / total_w, w4 / total_w
        
    # 1. Sentiment Deficit: sentiment in [-1, 1] -> deficit in [0, 1]
    clamped_sentiment = max(-1.0, min(1.0, float(mean_sentiment)))
    sentiment_deficit = (1.0 - clamped_sentiment) / 2.0
    
    # 2. Sentiment Volatility
    sentiment_volatility = max(0.0, min(1.0, float(sentiment_std)))
    
    # 3. Late Night Ratio
    night_ratio = max(0.0, min(1.0, float(late_night_ratio)))
    
    # 4. Latency
    norm_latency = max(0.0, min(1.0, float(response_latency_hrs) / max_latency_ref))
    
    spsvi = (
        w1 * sentiment_deficit +
        w2 * sentiment_volatility +
        w3 * night_ratio +
        w4 * norm_latency
    )
    
    return float(np.clip(spsvi, 0.0, 1.0))

def compute_spsvi_dataframe(
    df: pd.DataFrame,
    mean_sentiment_col: str = "mean_sentiment",
    sentiment_std_col: str = "sentiment_std",
    late_night_ratio_col: str = "late_night_ratio",
    response_latency_col: str = "avg_response_latency_hrs",
    weights: Dict[str, float] = None,
    output_col: str = "spsvi_score",
    max_latency_ref: float = 48.0
) -> pd.DataFrame:
    """
    Applies SPSVI computation across a pandas DataFrame.
    """
    result_df = df.copy()
    
    # Fill missing values with default neutral values
    mean_sent = result_df[mean_sentiment_col].fillna(0.0).values
    sent_std = result_df[sentiment_std_col].fillna(0.0).values
    late_ratio = result_df[late_night_ratio_col].fillna(0.0).values
    latency = result_df[response_latency_col].fillna(12.0).values
    
    spsvi_scores = [
        compute_spsvi_single(
            mean_sentiment=m,
            sentiment_std=s,
            late_night_ratio=r,
            response_latency_hrs=l,
            weights=weights,
            max_latency_ref=max_latency_ref
        )
        for m, s, r, l in zip(mean_sent, sent_std, late_ratio, latency)
    ]
    
    result_df[output_col] = spsvi_scores
    return result_df
