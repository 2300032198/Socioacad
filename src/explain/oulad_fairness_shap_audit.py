"""Post-Hoc Subgroup Fairness & Academic+VLE Global SHAP Audit (Phase 7.5.4 Stage S5).

Reads frozen v1.2.0 Day 56 holdout predictions and v1.2.0 release artifacts strictly
read-only, generating:
- reports/oulad_v1_2_0/fairness_audit.json (aggregated subgroup metrics; zero PII)
- reports/oulad_v1_2_0/shap_global_importance.csv (49 Academic+VLE features ranked by |SHAP|)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.features.oulad_tier1_pipeline import compute_sha256

DEFAULT_DATA_DIR = Path("data/processed/oulad_canonical")
DEFAULT_RELEASE_DIR = Path("models/releases/v1.2.0")
DEFAULT_REPORT_DIR = Path("reports/oulad_v1_2_0")

PROTECTED_ATTRIBUTES: Tuple[str, ...] = (
    "gender",
    "imd_band",
    "age_band",
    "disability",
    "region",
    "highest_education",
)
JOIN_KEYS: List[str] = ["code_module", "code_presentation", "id_student"]


def _compute_subgroup_metrics(grp: pd.DataFrame) -> Dict[str, Any]:
    """Compute aggregated fairness & performance metrics for one subgroup."""
    y_true = grp["is_at_risk"].to_numpy(dtype=int)
    y_prob = grp["pred_prob"].to_numpy(dtype=float)
    y_pred = grp["pred_label"].to_numpy(dtype=int)

    n = int(len(grp))
    pos_mask = y_true == 1
    neg_mask = y_true == 0

    tpr = float(np.mean(y_pred[pos_mask] == 1)) if np.any(pos_mask) else None
    fpr = float(np.mean(y_pred[neg_mask] == 1)) if np.any(neg_mask) else None
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 1e-7, 1.0 - 1e-7)))

    return {
        "n": n,
        "positive_rate": round(float(np.mean(y_true)), 6),
        "flagged_rate": round(float(np.mean(y_pred)), 6),
        "tpr": round(tpr, 6) if tpr is not None else None,
        "fpr": round(fpr, 6) if fpr is not None else None,
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "brier": round(brier, 6),
    }


def compute_fairness_audit(
    preds_path: Path = DEFAULT_REPORT_DIR / "t56_track_a_holdout_predictions.parquet",
    fairness_meta_path: Path = DEFAULT_DATA_DIR / "fairness_metadata.parquet",
) -> Dict[str, Any]:
    """Perform post-hoc 1:1 joined subgroup fairness audit across all 6 protected attributes."""
    preds = pd.read_parquet(preds_path)
    meta = pd.read_parquet(fairness_meta_path)

    joined = preds.merge(meta, on=JOIN_KEYS, how="inner", validate="one_to_one", suffixes=("", "_meta"))
    if len(joined) != len(preds):
        raise AssertionError(f"1:1 join row mismatch: {len(joined)} != {len(preds)}")

    attributes_report: Dict[str, Any] = {}
    for attr in PROTECTED_ATTRIBUTES:
        series = joined[attr].fillna("Missing").astype(str)
        subgroups: Dict[str, Any] = {}
        for val in sorted(series.unique()):
            sub_df = joined.loc[series == val]
            subgroups[val] = _compute_subgroup_metrics(sub_df)

        tprs = [v["tpr"] for v in subgroups.values() if v["tpr"] is not None]
        fprs = [v["fpr"] for v in subgroups.values() if v["fpr"] is not None]
        flagged = [v["flagged_rate"] for v in subgroups.values()]

        attributes_report[attr] = {
            "subgroup_count": len(subgroups),
            "total_rows_audited": int(sum(v["n"] for v in subgroups.values())),
            "min_subgroup_n": int(min(v["n"] for v in subgroups.values())),
            "max_tpr_gap": round(max(tprs) - min(tprs), 6) if len(tprs) > 1 else 0.0,
            "max_fpr_gap": round(max(fprs) - min(fprs), 6) if len(fprs) > 1 else 0.0,
            "max_demographic_parity_gap": round(max(flagged) - min(flagged), 6) if len(flagged) > 1 else 0.0,
            "subgroups": subgroups,
        }

    return {
        "phase": "7.5.4-S5",
        "release_version": "v1.2.0",
        "primary_horizon_day": 56,
        "holdout_rows_audited": int(len(joined)),
        "protected_attributes": list(PROTECTED_ATTRIBUTES),
        "pii_exported": False,
        "attributes": attributes_report,
    }


def compute_global_shap_importance(
    preds_path: Path = DEFAULT_REPORT_DIR / "t56_track_a_holdout_predictions.parquet",
    tier1_t56_path: Path = DEFAULT_DATA_DIR / "tier1_features_t56.parquet",
    release_dir: Path = DEFAULT_RELEASE_DIR,
) -> pd.DataFrame:
    """Compute deterministic TreeSHAP global importance across all 49 Academic+VLE features."""
    preds = pd.read_parquet(preds_path)[JOIN_KEYS]
    t56_df = pd.read_parquet(tier1_t56_path)
    holdout_df = preds.merge(t56_df, on=JOIN_KEYS, how="inner", validate="one_to_one")
    if len(holdout_df) != len(preds):
        raise AssertionError(f"Holdout feature alignment mismatch: {len(holdout_df)} != {len(preds)}")

    pipe = joblib.load(release_dir / "preprocessing_pipeline.joblib")
    model = joblib.load(release_dir / "best_model.joblib")
    bg = np.load(release_dir / "shap_background.npy")

    feature_names = list(pipe.feature_names_out_)
    if len(feature_names) != 49 or bg.shape != (200, 49):
        raise AssertionError(f"Unexpected v1.2.0 feature/bg shape: {len(feature_names)}, {bg.shape}")

    for demo in PROTECTED_ATTRIBUTES:
        if any(demo in f for f in feature_names):
            raise AssertionError(f"Protected demographic attribute '{demo}' found in SHAP features!")

    X_holdout = pipe.transform(holdout_df)
    explainer = shap.TreeExplainer(model)
    shap_vals = np.asarray(explainer.shap_values(X_holdout), dtype=np.float64)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]
    if shap_vals.shape != (len(holdout_df), len(feature_names)):
        raise AssertionError(f"Unexpected SHAP matrix shape: {shap_vals.shape}")
    if not np.isfinite(shap_vals).all():
        raise AssertionError("Non-finite values detected in SHAP matrix.")

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)

    df_imp = pd.DataFrame({
        "feature_name": feature_names,
        "mean_abs_shap": np.round(mean_abs, 8),
        "mean_shap": np.round(mean_signed, 8),
    }).sort_values(["mean_abs_shap", "feature_name"], ascending=[False, True]).reset_index(drop=True)
    df_imp.insert(0, "rank", np.arange(1, len(df_imp) + 1))
    return df_imp


def run_stage_s5_audit(
    data_dir: Path = DEFAULT_DATA_DIR,
    release_dir: Path = DEFAULT_RELEASE_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
) -> Dict[str, Any]:
    """Execute Stage S5 fairness & SHAP audit and write reports/oulad_v1_2_0/ outputs."""
    report_dir.mkdir(parents=True, exist_ok=True)
    preds_path = report_dir / "t56_track_a_holdout_predictions.parquet"
    fairness_meta_path = data_dir / "fairness_metadata.parquet"
    tier1_t56_path = data_dir / "tier1_features_t56.parquet"

    fairness_report = compute_fairness_audit(
        preds_path=preds_path,
        fairness_meta_path=fairness_meta_path,
    )
    shap_df = compute_global_shap_importance(
        preds_path=preds_path,
        tier1_t56_path=tier1_t56_path,
        release_dir=release_dir,
    )

    fairness_out = report_dir / "fairness_audit.json"
    shap_out = report_dir / "shap_global_importance.csv"

    fairness_out.write_text(json.dumps(fairness_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shap_df.to_csv(shap_out, index=False)

    return {
        "phase": "7.5.4-S5",
        "fairness_audit_sha256": compute_sha256(fairness_out),
        "shap_global_importance_sha256": compute_sha256(shap_out),
        "holdout_rows_audited": fairness_report["holdout_rows_audited"],
        "shap_feature_count": int(len(shap_df)),
        "top_5_features": shap_df.head(5)[["rank", "feature_name", "mean_abs_shap"]].to_dict(orient="records"),
    }


if __name__ == "__main__":
    summary = run_stage_s5_audit()
    print(json.dumps(summary, indent=2))
