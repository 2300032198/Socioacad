import pytest
import numpy as np
from src.ensemble.base_learners import BaseLearnerSuite
from src.ensemble.ccse_meta import ClusterConditionedStackingEnsemble

def test_ensemble_base_learners_and_ccse():
    """Verify base learners OOF generation and CCSE cluster conditioning."""
    np.random.seed(42)
    n = 120
    d = 10
    
    X = np.random.randn(n, d)
    y = np.random.choice([0, 1], size=n, p=[0.6, 0.4])
    clusters = np.random.choice([0, 1, 2, 3], size=n)
    
    suite = BaseLearnerSuite(random_state=42, n_splits=3)
    oof_probs = suite.fit_oof(X, y)
    
    assert oof_probs.shape == (n, 4)
    assert np.all(oof_probs >= 0.0) and np.all(oof_probs <= 1.0)
    
    # Fit CCSE
    ccse = ClusterConditionedStackingEnsemble(random_state=42)
    ccse.fit(oof_probs, y, clusters)
    
    test_base_probs = suite.predict_base_probs(X[:20])
    test_clusters = clusters[:20]
    
    final_probs = ccse.predict_proba(test_base_probs, test_clusters)
    final_preds = ccse.predict(test_base_probs, test_clusters)
    
    assert len(final_probs) == 20
    assert len(final_preds) == 20
    assert np.all(final_probs >= 0.0) and np.all(final_probs <= 1.0)
