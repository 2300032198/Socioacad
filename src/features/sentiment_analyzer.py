import numpy as np
import pandas as pd
from typing import List, Dict

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader_analyzer = SentimentIntensityAnalyzer()
except ImportError:
    vader_analyzer = None

def get_vader_sentiment(text: str) -> float:
    """Computes compound VADER sentiment score in [-1.0, 1.0]."""
    if vader_analyzer is None or not isinstance(text, str) or not text.strip():
        return 0.0
    scores = vader_analyzer.polarity_scores(text)
    return scores.get("compound", 0.0)

def extract_student_sentiment_features(posts_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts aggregated sentiment features per student:
    - mean_sentiment
    - sentiment_std (volatility)
    - negative_post_ratio
    - positive_post_ratio
    - posting_frequency (total posts)
    - late_night_ratio
    - avg_response_latency_hrs
    - engagement_diversity (entropy of post types)
    """
    if "sentiment_polarity" not in posts_df.columns:
        posts_df["sentiment_polarity"] = posts_df["text"].apply(get_vader_sentiment)
        
    records = []
    grouped = posts_df.groupby("id_student")
    
    for sid, group in grouped:
        polarities = group["sentiment_polarity"].values
        mean_sent = np.mean(polarities)
        sent_std = np.std(polarities) if len(polarities) > 1 else 0.0
        
        neg_ratio = np.mean(polarities < -0.05)
        pos_ratio = np.mean(polarities > 0.05)
        
        post_count = len(group)
        late_night_ratio = group["is_late_night"].mean() if "is_late_night" in group else 0.0
        avg_latency = group["response_latency_hrs"].mean() if "response_latency_hrs" in group else 12.0
        
        # Engagement diversity: entropy over post types (question, discussion, resource, venting)
        type_counts = group["post_type"].value_counts(normalize=True).values if "post_type" in group else [1.0]
        diversity_entropy = -np.sum(type_counts * np.log2(type_counts + 1e-9))
        
        records.append({
            "id_student": sid,
            "mean_sentiment": round(float(mean_sent), 4),
            "sentiment_std": round(float(sent_std), 4),
            "sentiment_volatility": round(float(sent_std), 4),
            "negative_post_ratio": round(float(neg_ratio), 4),
            "positive_post_ratio": round(float(pos_ratio), 4),
            "posting_frequency": post_count,
            "late_night_ratio": round(float(late_night_ratio), 4),
            "avg_response_latency_hrs": round(float(avg_latency), 2),
            "engagement_diversity": round(float(diversity_entropy), 4)
        })
        
    return pd.DataFrame(records)
