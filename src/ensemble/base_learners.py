import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.utils.logger import setup_logger

logger = setup_logger("BaseLearners")

class BaseLearnerSuite:
    """
    Trains and manages heterogeneous Base Learners for Stacking:
    - Random Forest
    - XGBoost
    - Support Vector Classifier (RBF kernel, probability=True)
    - Multi-Layer Perceptron (NN)
    
    Produces Out-Of-Fold (OOF) prediction probabilities for Meta-Learner training.
    """
    def __init__(self, random_state: int = 42, n_splits: int = 5):
        self.random_state = random_state
        self.n_splits = n_splits
        self.models = {}
        self.learner_names = ["rf", "xgb", "svm", "mlp"]

    def _init_models(self) -> dict:
        return {
            "rf": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=self.random_state, n_jobs=-1),
            "xgb": XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.05, random_state=self.random_state, eval_metric="logloss"),
            "svm": SVC(kernel="rbf", C=1.5, probability=True, random_state=self.random_state),
            "mlp": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=self.random_state, early_stopping=True)
        }

    def fit_oof(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Fits base learners with Stratified K-Fold cross-validation,
        and generates an Out-Of-Fold (OOF) prediction probability matrix: [N_samples, N_learners].
        """
        n_samples = len(X)
        n_learners = len(self.learner_names)
        oof_probs = np.zeros((n_samples, n_learners), dtype=np.float32)
        
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]
            
            fold_models = self._init_models()
            
            for l_idx, name in enumerate(self.learner_names):
                clf = fold_models[name]
                clf.fit(X_tr, y_tr)
                probs = clf.predict_proba(X_val)[:, 1]
                oof_probs[val_idx, l_idx] = probs
                
        # Train final models on ALL training data for inference
        self.models = self._init_models()
        for name in self.learner_names:
            logger.info(f"Fitting final full base learner: {name.upper()}")
            self.models[name].fit(X, y)
            
        return oof_probs

    def predict_base_probs(self, X: np.ndarray) -> np.ndarray:
        """
        Generates base learner prediction probabilities: [N_samples, N_learners].
        """
        n_samples = len(X)
        probs_matrix = np.zeros((n_samples, len(self.learner_names)), dtype=np.float32)
        
        for l_idx, name in enumerate(self.learner_names):
            probs_matrix[:, l_idx] = self.models[name].predict_proba(X)[:, 1]
            
        return probs_matrix

    def save(self, output_dir: str = "models/ensemble"):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, Path(output_dir) / "base_learners.joblib")
        logger.info(f"Saved base learners to {output_dir}/base_learners.joblib")

    def load(self, model_path: str = "models/ensemble/base_learners.joblib"):
        self.models = joblib.load(model_path)
