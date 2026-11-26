import pytest
import numpy as np
import pandas as pd
from src.clustering.dbpc import DigitalBehaviourPersonaClusterer

def test_dbpc_fit_and_persona_assignment():
    """Test clustering convergence, silhouette evaluation, and persona mapping."""
    np.random.seed(42)
    n = 100
    
    df = pd.DataFrame({
        "posting_frequency": np.random.poisson(5, n),
        "late_night_ratio": np.random.uniform(0.1, 0.9, n),
        "sentiment_volatility": np.random.uniform(0.0, 0.8, n),
        "engagement_diversity": np.random.uniform(0.5, 2.0, n),
        "avg_response_latency_hrs": np.random.exponential(12, n),
        "degree_centrality": np.random.uniform(0.01, 0.25, n),
        "spsvi_score": np.random.uniform(0.1, 0.9, n)
    })
    
    clusterer = DigitalBehaviourPersonaClusterer(n_clusters=4, random_state=42)
    comp = clusterer.fit_and_compare(df)
    
    assert "KMeans" in comp
    assert "GMM" in comp
    assert clusterer.best_model is not None
    assert len(clusterer.persona_map) == 4
    
    # Test inference prediction
    c_ids, personas = clusterer.predict(df)
    assert len(c_ids) == n
    assert len(personas) == n
    assert set(personas).issubset({"Consistent Engager", "Night Owl", "Crammer", "Low Digital Footprint"})
