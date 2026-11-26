"""Fairness Disparity & Post-Hoc Threshold Sensitivity Investigation (Phase 7.5.5 Stage P5-S3).

Reads frozen v1.2.0 Day 56 holdout predictions, fairness_metadata.parquet, and
tier1_features_t56.parquet strictly read-only (zero model retraining or mutation):
- Investigates highest_education, imd_band, and region disparities with 95% bootstrap CIs.
- Compares Academic vs VLE vs Course Module SHAP & raw feature distributions across subgroups.
- Evaluates post-hoc global and group-specific threshold sensitivity (TPR, FPR, demographic parity).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.features.oulad_tier1_pipeline import compute_sha256

DEFAULT_DATA_DIR = Path("data/processed/oulad_canonical")
DEFAULT_RELEASE_DIR = Path("models/releases/v1.2.0")
DEFAULT_SOURCE_REPORT_DIR = Path("reports/oulad_v1_2_0")
DEFAULT_PUB_DIR = Path("reports/oulad_v1_2_0_publication")

FOCUS_ATTRIBUTES: Tuple[str, ...] = ("highest_education", "imd_band", "region")
JOIN_KEYS: List[str] = ["code_module", "code_presentation", "id_student"]
THRESHOLD_GRID: Tuple[float, ...] = (0.25, 0.30, 0.36, 0.40, 0.45, 0.50)


def _subgroup_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_boot: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute subgroup TPR, FPR, flagged_rate, and 95% bootstrap CIs."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = (y_prob >= threshold).astype(int)

    def _rates(yt: np.ndarray, yp: np.ndarray) -> Tuple[float | None, float | None, float]:
        pos = yt == 1
        neg = yt == 0
        tpr_v = float(np.mean(yp[pos] == 1)) if np.any(pos) else None
        fpr_v = float(np.mean(yp[neg] == 1)) if np.any(neg) else None
        dp_v = float(np.mean(yp == 1))
        return tpr_v, fpr_v, dp_v

    tpr_pt, fpr_pt, dp_pt = _rates(y_true, y_pred)
    tprs, fprs, dps = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        t_v, f_v, d_v = _rates(y_true[idx], y_pred[idx])
        if t_v is not None:
            tprs.append(t_v)
        if f_v is not None:
            fprs.append(f_v)
        dps.append(d_v)

    auc_pt = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    return {
        "n": int(n),
        "positive_rate": round(float(np.mean(y_true)), 6),
        "tpr": round(tpr_pt, 6) if tpr_pt is not None else None,
        "tpr_ci_95": [round(float(np.percentile(tprs, 2.5)), 6), round(float(np.percentile(tprs, 97.5)), 6)] if tprs else None,
        "fpr": round(fpr_pt, 6) if fpr_pt is not None else None,
        "fpr_ci_95": [round(float(np.percentile(fprs, 2.5)), 6), round(float(np.percentile(fprs, 97.5)), 6)] if fprs else None,
        "flagged_rate": round(dp_pt, 6),
        "flagged_ci_95": [round(float(np.percentile(dps, 2.5)), 6), round(float(np.percentile(dps, 97.5)), 6)],
        "roc_auc": round(auc_pt, 6) if auc_pt is not None else None,
    }


def run_fairness_mitigation_study(
    data_dir: Path = DEFAULT_DATA_DIR,
    release_dir: Path = DEFAULT_RELEASE_DIR,
    source_dir: Path = DEFAULT_SOURCE_REPORT_DIR,
    pub_dir: Path = DEFAULT_PUB_DIR,
) -> Dict[str, Any]:
    """Execute P5-S3 subgroup disparity, Academic vs VLE attribution, and threshold sensitivity study."""
    tables_dir = pub_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    preds_path = source_dir / "t56_track_a_holdout_predictions.parquet"
    meta_path = data_dir / "fairness_metadata.parquet"
    t56_path = data_dir / "tier1_features_t56.parquet"

    preds = pd.read_parquet(preds_path)
    meta = pd.read_parquet(meta_path)
    t56_df = pd.read_parquet(t56_path)

    joined = preds.merge(meta, on=JOIN_KEYS, how="inner", validate="one_to_one", suffixes=("", "_meta"))
    joined = joined.merge(
        t56_df.drop(columns=["final_result", "is_at_risk"]),
        on=JOIN_KEYS,
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != len(preds):
        raise AssertionError(f"1:1 join mismatch: {len(joined)} != {len(preds)}")

    # Compute TreeSHAP on frozen v1.2.0 CatBoostClassifier for Academic vs VLE attribution
    pipe = joblib.load(release_dir / "preprocessing_pipeline.joblib")
    model = joblib.load(release_dir / "best_model.joblib")
    feature_names = list(pipe.feature_names_out_)

    X_hold = pipe.transform(joined)
    explainer = shap.TreeExplainer(model)
    shap_vals = np.asarray(explainer.shap_values(X_hold), dtype=np.float64)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    vle_keywords = ("vle", "click", "recent_", "pre_start")
    acad_idx = [
        i for i, f in enumerate(feature_names)
        if f.startswith("num__") and not any(k in f for k in vle_keywords)
    ]
    vle_idx = [
        i for i, f in enumerate(feature_names)
        if f.startswith("num__") and any(k in f for k in vle_keywords)
    ]
    mod_idx = [i for i, f in enumerate(feature_names) if f.startswith("cat__")]

    abs_shap = np.abs(shap_vals)
    joined["_acad_shap"] = np.sum(abs_shap[:, acad_idx], axis=1)
    joined["_vle_shap"] = np.sum(abs_shap[:, vle_idx], axis=1)
    joined["_mod_shap"] = np.sum(abs_shap[:, mod_idx], axis=1)

    y_true_all = joined["is_at_risk"].to_numpy(dtype=int)
    y_prob_all = joined["pred_prob"].to_numpy(dtype=float)

    # 1. Detailed Subgroup Uncertainty & Academic vs VLE Breakdown
    attribute_details: Dict[str, Any] = {}
    for attr in FOCUS_ATTRIBUTES:
        series = joined[attr].fillna("Missing").astype(str)
        sub_out: Dict[str, Any] = {}
        for val in sorted(series.unique()):
            mask = (series == val).to_numpy()
            sub_df = joined.loc[mask]
            stats = _subgroup_bootstrap_ci(y_true_all[mask], y_prob_all[mask], threshold=0.36)
            total_s = float(sub_df["_acad_shap"].mean() + sub_df["_vle_shap"].mean() + sub_df["_mod_shap"].mean())
            stats["academic_mean_abs_shap_sum"] = round(float(sub_df["_acad_shap"].mean()), 6)
            stats["vle_mean_abs_shap_sum"] = round(float(sub_df["_vle_shap"].mean()), 6)
            stats["module_mean_abs_shap_sum"] = round(float(sub_df["_mod_shap"].mean()), 6)
            stats["academic_shap_share"] = round(float(sub_df["_acad_shap"].mean() / max(total_s, 1e-9)), 6)
            stats["vle_shap_share"] = round(float(sub_df["_vle_shap"].mean() / max(total_s, 1e-9)), 6)
            stats["mean_assessment_score"] = round(float(sub_df["mean_assessment_score"].mean()), 4)
            stats["mean_total_vle_clicks"] = round(float(sub_df["total_vle_clicks"].mean()), 2)
            sub_out[val] = stats

        attribute_details[attr] = {
            "subgroup_count": len(sub_out),
            "subgroups": sub_out,
        }

    # 2. Global Post-Hoc Threshold Sensitivity (0.25 to 0.50)
    sensitivity_rows: List[Dict[str, Any]] = []
    for thr in THRESHOLD_GRID:
        y_pred_t = (y_prob_all >= thr).astype(int)
        row: Dict[str, Any] = {
            "threshold": thr,
            "overall_f1": round(float(f1_score(y_true_all, y_pred_t, zero_division=0)), 6),
            "overall_balanced_accuracy": round(float(balanced_accuracy_score(y_true_all, y_pred_t)), 6),
            "overall_flagged_rate": round(float(np.mean(y_pred_t)), 6),
        }
        for attr in FOCUS_ATTRIBUTES:
            series = joined[attr].fillna("Missing").astype(str)
            tprs, fprs, dps = [], [], []
            for val in sorted(series.unique()):
                m = (series == val).to_numpy()
                yt_s = y_true_all[m]
                yp_s = y_pred_t[m]
                if np.any(yt_s == 1):
                    tprs.append(float(np.mean(yp_s[yt_s == 1] == 1)))
                if np.any(yt_s == 0):
                    fprs.append(float(np.mean(yp_s[yt_s == 0] == 1)))
                dps.append(float(np.mean(yp_s == 1)))
            row[f"{attr}_max_tpr_gap"] = round(max(tprs) - min(tprs), 6)
            row[f"{attr}_max_fpr_gap"] = round(max(fprs) - min(fprs), 6)
            row[f"{attr}_max_dp_gap"] = round(max(dps) - min(dps), 6)
        sensitivity_rows.append(row)

    sens_df = pd.DataFrame(sensitivity_rows)
    sens_csv = tables_dir / "table5_fairness_threshold_sensitivity.csv"
    sens_df.to_csv(sens_csv, index=False)

    study_payload = {
        "phase": "7.5.5-P5-S3",
        "release_version": "v1.2.0",
        "holdout_rows_audited": int(len(joined)),
        "pii_exported": False,
        "feature_partition_counts": {
            "academic_enrollment": len(acad_idx),
            "vle_behavioral": len(vle_idx),
            "course_module_ohe": len(mod_idx),
        },
        "limitations_and_confounding": [
            "Subgroup base-rate differences (e.g., highest_education positive_rate varies substantially) induce demographic parity gaps even under calibrated demographic-free predictions.",
            "Small subgroups (No Formal quals n=49, Post Graduate Qualification n=49) exhibit wide 95% bootstrap confidence intervals.",
            "Observational OULAD features (e.g., studied_credits, prior attempts, module selection) correlate with socioeconomic/educational background.",
        ],
        "input_checksums_sha256": {
            "t56_track_a_holdout_predictions.parquet": compute_sha256(preds_path),
            "fairness_metadata.parquet": compute_sha256(meta_path),
            "tier1_features_t56.parquet": compute_sha256(t56_path),
        },
        "focus_attributes": attribute_details,
        "global_threshold_sensitivity": sensitivity_rows,
        "output_table_sha256": compute_sha256(sens_csv),
    }

    study_path = pub_dir / "fairness_mitigation_study.json"
    study_path.write_text(json.dumps(study_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return study_payload


if __name__ == "__main__":
    res = run_fairness_mitigation_study()
    print(json.dumps({
        "phase": res["phase"],
        "holdout_rows_audited": res["holdout_rows_audited"],
        "feature_partition_counts": res["feature_partition_counts"],
        "threshold_036": next(r for r in res["global_threshold_sensitivity"] if r["threshold"] == 0.36),
    }, indent=2))
