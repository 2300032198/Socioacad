import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from pathlib import Path

from src.utils.logger import setup_logger

logger = setup_logger("SHAP_Explainer")


class SocioAcadSHAPExplainer:
    """
    Computes global and per-student local feature attributions using SHAP.
    Note: SHAP values quantify statistical feature associations with model predictions,
    not proven causal relationships.
    """

    def __init__(self, model=None, feature_names: list = None):
        self.model = model
        self.feature_names = feature_names or []
        self.explainer = None
        self.expected_value = None

    def fit(self, background_data: np.ndarray):
        """Initializes TreeExplainer or falls back to model-agnostic SHAP Explainer."""
        logger.info(f"Initializing SHAP explainer with {len(background_data)} background samples...")
        try:
            self.explainer = shap.TreeExplainer(self.model)
        except Exception as e:
            logger.warning(f"TreeExplainer failed ({e}), falling back to function explainer...")
            predict_fn = getattr(self.model, "predict_proba", self.model)
            self.explainer = shap.Explainer(predict_fn, background_data)

    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Computes SHAP values matrix: [N_samples, N_features] for positive (at-risk) class."""
        shap_res = self.explainer(X)
        if hasattr(shap_res, "values"):
            values = shap_res.values
            if len(values.shape) == 3:
                values = values[:, :, 1]
            return values
        elif isinstance(shap_res, list) and len(shap_res) == 2:
            return np.array(shap_res[1])
        return np.array(shap_res)

    def get_global_importance(self, X: np.ndarray, top_k: int = 15) -> pd.DataFrame:
        """Computes global mean(|SHAP|) feature importance across a cohort."""
        shap_vals = self.compute_shap_values(X)
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        mean_signed = np.mean(shap_vals, axis=0)
        names = [
            self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}"
            for i in range(len(mean_abs))
        ]
        df = pd.DataFrame({
            "feature": names,
            "mean_abs_shap": np.round(mean_abs, 5),
            "mean_signed_shap": np.round(mean_signed, 5),
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return df.head(top_k)

    def save_global_summary_plot(self, X: np.ndarray, out_path: str = "reports/figures/shap_global_importance.png", top_k: int = 15):
        """Saves a horizontal bar chart of top-K global SHAP feature associations."""
        imp_df = self.get_global_importance(X, top_k=top_k).iloc[::-1]
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = ["#F28C28" if v > 0 else "#239B56" for v in imp_df["mean_signed_shap"]]
        ax.barh(imp_df["feature"], imp_df["mean_abs_shap"], color=colors)
        ax.set_xlabel("Mean |SHAP Value| (Associated Impact on Risk Log-Odds / Probability)")
        ax.set_title("Global SHAP Feature Associations (Orange = Avg Risk-Increasing, Green = Avg Protective)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path

    def explain_student(self, student_features: np.ndarray, top_k: int = 5) -> dict:
        """
        Extracts top-K positive (risk-increasing) and negative (protective) feature associations
        for an individual student.
        """
        if len(student_features.shape) == 1:
            student_features = student_features.reshape(1, -1)

        shap_vals = self.compute_shap_values(student_features)[0]
        feature_vals = student_features[0]
        ranked_indices = np.argsort(-np.abs(shap_vals))

        risk_drivers = []
        protective_factors = []

        for idx in ranked_indices:
            feat_name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            feat_val = float(feature_vals[idx])
            s_val = float(shap_vals[idx])

            item = {
                "feature": feat_name,
                "value": round(feat_val, 3),
                "shap_impact": round(s_val, 4),
            }
            if s_val > 0:
                risk_drivers.append(item)
            else:
                protective_factors.append(item)

        return {
            "top_risk_drivers": risk_drivers[:top_k],
            "top_protective_factors": protective_factors[:top_k],
            "all_shap_values": dict(zip(self.feature_names, [round(float(v), 4) for v in shap_vals])),
            "disclaimer": "SHAP values indicate statistical feature associations, not proven causal effects.",
        }
