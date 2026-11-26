import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

from src.utils.logger import setup_logger

logger = setup_logger("DBPC_Clustering")

DEFAULT_CLUSTER_FEATURES = [
    "posting_frequency",
    "late_night_ratio",
    "sentiment_volatility",
    "engagement_diversity",
    "avg_response_latency_hrs",
    "degree_centrality",
    "spsvi_score"
]

class DigitalBehaviourPersonaClusterer:
    """
    Digital Behaviour Persona Clustering (DBPC) Engine.
    Fits K-Means, Gaussian Mixture Models (GMM), and DBSCAN across digital interaction features,
    compares Silhouette score and Davies-Bouldin index, and automatically annotates clusters
    with interpretable persona profiles.
    """
    def __init__(
        self,
        features: list = None,
        n_clusters: int = 4,
        random_state: int = 42
    ):
        self.features = features or DEFAULT_CLUSTER_FEATURES
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.best_model_name = None
        self.best_model = None
        self.persona_map = {} # cluster_id -> persona_name
        self.cluster_centroids = None
        self.metrics_summary = {}

    def fit_and_compare(self, df: pd.DataFrame) -> dict:
        """
        Fits K-Means, GMM, and DBSCAN; selects best algorithm via Silhouette score.
        """
        logger.info(f"Fitting DBPC on {len(df)} samples with features: {self.features}")
        
        # Prepare feature matrix
        X_raw = df[self.features].fillna(0.0).values
        X_scaled = self.scaler.fit_transform(X_raw)
        
        models = {
            "KMeans": KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10),
            "GMM": GaussianMixture(n_components=self.n_clusters, random_state=self.random_state),
            "DBSCAN": DBSCAN(eps=1.2, min_samples=15)
        }
        
        comparison = {}
        
        for name, model in models.items():
            if name == "GMM":
                labels = model.fit_predict(X_scaled)
            elif name == "DBSCAN":
                labels = model.fit_predict(X_scaled)
            else:
                labels = model.fit_predict(X_scaled)
                
            unique_labels = np.unique(labels)
            # Filter noise (-1) for DBSCAN if calculating metrics
            valid_mask = labels != -1
            
            if len(np.unique(labels[valid_mask])) > 1:
                sil = float(silhouette_score(X_scaled[valid_mask], labels[valid_mask]))
                db = float(davies_bouldin_score(X_scaled[valid_mask], labels[valid_mask]))
            else:
                sil = -1.0
                db = 999.0
                
            comparison[name] = {
                "silhouette_score": sil,
                "davies_bouldin_index": db,
                "num_clusters_found": len(unique_labels),
                "model_obj": model,
                "labels": labels
            }
            logger.info(f"Algorithm: {name} | Silhouette: {sil:.4f} | Davies-Bouldin: {db:.4f}")
            
        # Select best model based on highest silhouette score (with preferred fixed K=4 for personas)
        # Usually KMeans or GMM provides stable partitions for predefined educational personas
        if comparison["KMeans"]["silhouette_score"] >= comparison["GMM"]["silhouette_score"]:
            self.best_model_name = "KMeans"
            self.best_model = comparison["KMeans"]["model_obj"]
            selected_labels = comparison["KMeans"]["labels"]
        else:
            self.best_model_name = "GMM"
            self.best_model = comparison["GMM"]["model_obj"]
            selected_labels = comparison["GMM"]["labels"]
            
        self.metrics_summary = {
            k: {"silhouette": v["silhouette_score"], "davies_bouldin": v["davies_bouldin_index"]}
            for k, v in comparison.items()
        }
        
        # Compute cluster centroids in original feature space
        df_clustered = df.copy()
        df_clustered["cluster_id"] = selected_labels
        self.cluster_centroids = df_clustered.groupby("cluster_id")[self.features].mean()
        
        # Annotate clusters to interpretable persona names
        self.persona_map = self._assign_persona_labels(self.cluster_centroids)
        logger.info(f"Assigned Personas: {self.persona_map}")
        
        return comparison

    def _assign_persona_labels(self, centroids: pd.DataFrame) -> dict:
        """
        Dynamically maps cluster centroids to 4 domain-interpretable personas:
        1. 'Consistent Engager': High posting frequency & centrality, low late night, low SPSVI
        2. 'Night Owl': High late night ratio (> 0.40) & moderate/high SPSVI
        3. 'Crammer': High response latency, moderate late night, moderate SPSVI, bursty
        4. 'Low Digital Footprint': Low posting frequency, low centrality, high latency
        """
        assigned = {}
        available_personas = ["Consistent Engager", "Night Owl", "Crammer", "Low Digital Footprint"]
        cluster_ids = list(centroids.index)
        
        # Heuristic matching based on centroid ranking
        # Night owl has highest late_night_ratio
        night_owl_id = centroids["late_night_ratio"].idxmax()
        assigned[night_owl_id] = "Night Owl"
        
        remaining = [c for c in cluster_ids if c not in assigned]
        
        # Low Digital Footprint has lowest posting_frequency
        low_footprint_id = centroids.loc[remaining, "posting_frequency"].idxmin()
        assigned[low_footprint_id] = "Low Digital Footprint"
        
        remaining = [c for c in cluster_ids if c not in assigned]
        
        # Consistent Engager has highest degree_centrality or posting_frequency among remainder
        if len(remaining) > 0:
            engager_id = centroids.loc[remaining, "degree_centrality"].idxmax()
            assigned[engager_id] = "Consistent Engager"
            
        remaining = [c for c in cluster_ids if c not in assigned]
        if len(remaining) > 0:
            assigned[remaining[0]] = "Crammer"
            
        return assigned

    def predict(self, df: pd.DataFrame) -> tuple:
        """
        Predicts cluster IDs and persona names for input data.
        Returns: (cluster_ids: np.ndarray, persona_labels: list)
        """
        X_raw = df[self.features].fillna(0.0).values
        X_scaled = self.scaler.transform(X_raw)
        
        if self.best_model_name == "GMM":
            cluster_ids = self.best_model.predict(X_scaled)
        else:
            cluster_ids = self.best_model.predict(X_scaled)
            
        persona_labels = [self.persona_map.get(cid, f"Cluster_{cid}") for cid in cluster_ids]
        return cluster_ids, persona_labels

    def save(self, output_dir: str = "models/clustering"):
        """Persists the clusterer artifact and scaler."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        artifact = {
            "features": self.features,
            "n_clusters": self.n_clusters,
            "scaler": self.scaler,
            "best_model_name": self.best_model_name,
            "best_model": self.best_model,
            "persona_map": self.persona_map,
            "cluster_centroids": self.cluster_centroids,
            "metrics_summary": self.metrics_summary
        }
        out_path = Path(output_dir) / "dbpc_model.joblib"
        joblib.dump(artifact, out_path)
        logger.info(f"Saved DBPC model artifact to {out_path}")

    @classmethod
    def load(cls, model_path: str = "models/clustering/dbpc_model.joblib"):
        """Loads a persisted DBPC artifact."""
        artifact = joblib.load(model_path)
        instance = cls(features=artifact["features"], n_clusters=artifact["n_clusters"])
        instance.scaler = artifact["scaler"]
        instance.best_model_name = artifact["best_model_name"]
        instance.best_model = artifact["best_model"]
        instance.persona_map = artifact["persona_map"]
        instance.cluster_centroids = artifact["cluster_centroids"]
        instance.metrics_summary = artifact["metrics_summary"]
        return instance
