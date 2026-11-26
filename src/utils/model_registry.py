import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class ExperimentRegistry:
    """Appends and queries structured experiment tracking records."""

    def __init__(self, registry_path: str = "reports/experiments/registry.csv"):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

    def log_experiment(
        self,
        model_name: str,
        dataset_version: str,
        feature_config: str,
        hyperparameters: Dict[str, Any],
        training_time_sec: float,
        cv_metrics: Dict[str, Any],
        holdout_metrics: Dict[str, Any],
        artifact_version: str,
    ):
        row = {
            "experiment_date": datetime.now(timezone.utc).isoformat(),
            "model_name": model_name,
            "dataset_version": dataset_version,
            "feature_config": feature_config,
            "hyperparameters": json.dumps(hyperparameters, default=str),
            "training_time_sec": round(float(training_time_sec), 3),
            "cv_accuracy_mean": round(float(cv_metrics.get("accuracy_mean", 0.0)), 4),
            "cv_f1_at_risk_mean": round(float(cv_metrics.get("f1_at_risk_mean", 0.0)), 4),
            "cv_auc_pr_mean": round(float(cv_metrics.get("auc_pr_mean", 0.0)), 4),
            "holdout_accuracy": round(float(holdout_metrics.get("accuracy", 0.0)), 4),
            "holdout_f1_at_risk": round(float(holdout_metrics.get("f1_at_risk", 0.0)), 4),
            "holdout_recall_at_risk": round(float(holdout_metrics.get("recall_at_risk", 0.0)), 4),
            "holdout_precision_at_risk": round(float(holdout_metrics.get("precision_at_risk", 0.0)), 4),
            "holdout_f1_macro": round(float(holdout_metrics.get("f1_macro", 0.0)), 4),
            "holdout_auc_roc": round(float(holdout_metrics.get("auc_roc", 0.0)), 4),
            "holdout_auc_pr": round(float(holdout_metrics.get("auc_pr", 0.0)), 4),
            "holdout_balanced_accuracy": round(float(holdout_metrics.get("balanced_accuracy", 0.0)), 4),
            "artifact_version": artifact_version,
        }
        df_new = pd.DataFrame([row])
        if self.registry_path.exists():
            df_existing = pd.read_csv(self.registry_path)
            df_all = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_all = df_new
        df_all.to_csv(self.registry_path, index=False)


def save_production_bundle(
    version: str,
    pipeline: Any,
    model: Any,
    calibrator: Any,
    threshold: float,
    shap_background: np.ndarray,
    metadata: Dict[str, Any],
    base_dir: str = "models/releases",
) -> Path:
    """Saves a versioned, validated production bundle with preprocessing, model, calibrator, and manifest."""
    bundle_dir = Path(base_dir) / version
    bundle_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, bundle_dir / "preprocessing_pipeline.joblib")
    joblib.dump(model, bundle_dir / "best_model.joblib")
    joblib.dump({"calibrator": calibrator, "threshold": float(threshold)}, bundle_dir / "calibrator_and_threshold.joblib")
    np.save(bundle_dir / "shap_background.npy", shap_background)

    manifest = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **metadata,
    }
    with open(bundle_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    # Update latest pointer file
    with open(Path(base_dir) / "latest.txt", "w", encoding="utf-8") as f:
        f.write(version)

    return bundle_dir


def load_production_bundle(version: Optional[str] = None, base_dir: str = "models/releases") -> Dict[str, Any]:
    """Loads and validates a versioned production bundle."""
    base = Path(base_dir)
    if version is None:
        latest_file = base / "latest.txt"
        if not latest_file.exists():
            raise FileNotFoundError(f"No latest release pointer found at {latest_file}")
        version = latest_file.read_text(encoding="utf-8").strip()

    bundle_dir = base / version
    required = [
        "preprocessing_pipeline.joblib",
        "best_model.joblib",
        "calibrator_and_threshold.joblib",
        "shap_background.npy",
        "manifest.json",
    ]
    for fname in required:
        if not (bundle_dir / fname).exists():
            raise FileNotFoundError(f"Missing required bundle artifact: {bundle_dir / fname}")

    pipeline = joblib.load(bundle_dir / "preprocessing_pipeline.joblib")
    model = joblib.load(bundle_dir / "best_model.joblib")
    cal_obj = joblib.load(bundle_dir / "calibrator_and_threshold.joblib")
    shap_bg = np.load(bundle_dir / "shap_background.npy")
    with open(bundle_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    if not getattr(pipeline, "is_fitted_", False):
        raise ValueError("Loaded preprocessing pipeline is not fitted.")

    return {
        "version": version,
        "pipeline": pipeline,
        "model": model,
        "calibrator": cal_obj["calibrator"],
        "threshold": float(cal_obj["threshold"]),
        "shap_background": shap_bg,
        "manifest": manifest,
    }
