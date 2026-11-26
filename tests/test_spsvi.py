import pytest
import numpy as np
import pandas as pd
from src.features.spsvi import compute_spsvi_single, compute_spsvi_dataframe

def test_spsvi_hand_computed_ideal_student():
    """
    Test Case 1: Ideal / Thriving Student
    - mean_sentiment = 1.0 -> deficit = (1 - 1)/2 = 0.0
    - sentiment_std = 0.0 -> volatility = 0.0
    - late_night_ratio = 0.0 -> night = 0.0
    - response_latency_hrs = 0.0 -> latency = 0.0
    Expected SPSVI = 0.0 (Minimal Vulnerability)
    """
    score = compute_spsvi_single(
        mean_sentiment=1.0,
        sentiment_std=0.0,
        late_night_ratio=0.0,
        response_latency_hrs=0.0
    )
    assert score == pytest.approx(0.0, abs=1e-5)

def test_spsvi_hand_computed_critical_distress_student():
    """
    Test Case 2: Maximum Distress Student
    - mean_sentiment = -1.0 -> deficit = (1 - (-1))/2 = 1.0
    - sentiment_std = 1.0 -> volatility = 1.0
    - late_night_ratio = 1.0 -> night = 1.0
    - response_latency_hrs = 48.0 -> latency = 48/48 = 1.0
    Expected SPSVI = 0.30(1.0) + 0.25(1.0) + 0.25(1.0) + 0.20(1.0) = 1.0
    """
    score = compute_spsvi_single(
        mean_sentiment=-1.0,
        sentiment_std=1.0,
        late_night_ratio=1.0,
        response_latency_hrs=48.0
    )
    assert score == pytest.approx(1.0, abs=1e-5)

def test_spsvi_hand_computed_crammer_night_owl():
    """
    Test Case 3: Moderate Risk Crammer
    Weights: w1=0.30, w2=0.25, w3=0.25, w4=0.20
    Inputs:
    - mean_sentiment = 0.2 -> deficit = (1 - 0.2)/2 = 0.40
    - sentiment_std = 0.60 -> volatility = 0.60
    - late_night_ratio = 0.80 -> night = 0.80
    - response_latency_hrs = 24.0 -> latency = 24/48 = 0.50
    
    Hand calculation:
    SPSVI = (0.30 * 0.40) + (0.25 * 0.60) + (0.25 * 0.80) + (0.20 * 0.50)
          = 0.12 + 0.15 + 0.20 + 0.10
          = 0.57
    """
    score = compute_spsvi_single(
        mean_sentiment=0.2,
        sentiment_std=0.6,
        late_night_ratio=0.8,
        response_latency_hrs=24.0,
        weights={
            "w1_sentiment_deficit": 0.30,
            "w2_sentiment_volatility": 0.25,
            "w3_late_night_ratio": 0.25,
            "w4_response_latency": 0.20
        }
    )
    assert score == pytest.approx(0.57, abs=1e-4)

def test_spsvi_dataframe_batch():
    """Test batch DataFrame calculation and output column integrity."""
    df = pd.DataFrame({
        "mean_sentiment": [1.0, -1.0, 0.2],
        "sentiment_std": [0.0, 1.0, 0.6],
        "late_night_ratio": [0.0, 1.0, 0.8],
        "avg_response_latency_hrs": [0.0, 48.0, 24.0]
    })
    
    result = compute_spsvi_dataframe(df)
    assert "spsvi_score" in result.columns
    assert len(result) == 3
    assert result["spsvi_score"].iloc[0] == pytest.approx(0.0, abs=1e-5)
    assert result["spsvi_score"].iloc[1] == pytest.approx(1.0, abs=1e-5)
    assert result["spsvi_score"].iloc[2] == pytest.approx(0.57, abs=1e-4)
