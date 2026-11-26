import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score, f1_score

from src.utils.logger import setup_logger

logger = setup_logger("CCSE_Meta")

class ClusterConditionedStackingEnsemble:
    """
    Cluster-Conditioned Stacking Ensemble (CCSE).
    Conditions meta-learning upon student digital behaviour persona clusters.
    
    Level 0: Heterogeneous Base Learners (RF, XGB, SVM, MLP) output probability vectors.
    Level 1: Dedicated cluster-specific Meta-Learners M_c for each persona c, plus fallback M_global.
    """
    def __init__(self, random_state: int = 42, meta_model_type: str = "logistic"):
        self.random_state = random_state
        self.meta_model_type = meta_model_type
        self.cluster_meta_models = {} # cluster_id -> model
        self.global_meta_model = None
        self.cluster_ids = []

    def _create_meta_classifier(self):
        if self.meta_model_type == "logistic":
            return LogisticRegression(C=1.0, random_state=self.random_state)
        return RidgeClassifier(random_state=self.random_state)

    def fit(self, base_oof_probs: np.ndarray, y: np.ndarray, cluster_assignments: np.ndarray):
        """
        Fits cluster-conditioned meta-learners:
        - Fits global meta-learner M_global on all samples.
        - Fits cluster-specific meta-learner M_c on samples belonging to cluster c.
        """
        logger.info(f"Fitting CCSE Meta-Learner on {len(y)} samples across {len(np.unique(cluster_assignments))} clusters.")
        
        # 1. Global Meta-Learner
        self.global_meta_model = self._create_meta_classifier()
        self.global_meta_model.fit(base_oof_probs, y)
        
        # 2. Cluster-Conditioned Meta-Learners
        self.cluster_ids = np.unique(cluster_assignments)
        
        for cid in self.cluster_ids:
            mask = (cluster_assignments == cid)
            n_cluster_samples = np.sum(mask)
            
            # If cluster has enough positive and negative instances
            y_c = y[mask]
            if len(np.unique(y_c)) > 1 and n_cluster_samples >= 15:
                meta_c = self._create_meta_classifier()
                meta_c.fit(base_oof_probs[mask], y_c)
                self.cluster_meta_models[cid] = meta_c
                logger.info(f"Fitted specialized Meta-Learner for Cluster {cid} (n={n_cluster_samples})")
            else:
                logger.warning(f"Cluster {cid} has limited samples/class diversity ({n_cluster_samples} samples). Using global meta-learner fallback.")
                self.cluster_meta_models[cid] = self.global_meta_model

    def predict_proba(self, base_probs: np.ndarray, cluster_assignments: np.ndarray) -> np.ndarray:
        """
        Computes final ensemble probability: P(risk = 1 | base_probs, cluster_id).
        """
        n_samples = len(base_probs)
        final_probs = np.zeros(n_samples, dtype=np.float32)
        
        for i in range(n_samples):
            cid = cluster_assignments[i]
            model = self.cluster_meta_models.get(cid, self.global_meta_model)
            
            p = model.predict_proba(base_probs[i:i+1])[:, 1]
            final_probs[i] = p[0]
            
        return final_probs

    def predict(self, base_probs: np.ndarray, cluster_assignments: np.ndarray, threshold: float = 0.50) -> np.ndarray:
        """Predicts binary classification: 1 (At-Risk) or 0 (Safe)."""
        probs = self.predict_proba(base_probs, cluster_assignments)
        return (probs >= threshold).astype(int)

    def save(self, output_dir: str = "models/ensemble"):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        artifact = {
            "cluster_meta_models": self.cluster_meta_models,
            "global_meta_model": self.global_meta_model,
            "cluster_ids": self.cluster_ids,
            "meta_model_type": self.meta_model_type
        }
        joblib.dump(artifact, Path(output_dir) / "ccse_model.joblib")
        logger.info(f"Saved CCSE meta-learners to {output_dir}/ccse_model.joblib")

    def load(self, model_path: str = "models/ensemble/ccse_model.joblib"):
        artifact = joblib.load(model_path)
        self.cluster_meta_models = artifact["cluster_meta_models"]
        self.global_meta_model = artifact["global_meta_model"]
        self.cluster_ids = artifact["cluster_ids"]
        self.meta_model_type = artifact["meta_model_type"]
