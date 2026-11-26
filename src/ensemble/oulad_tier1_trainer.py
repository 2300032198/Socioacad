"""Canonical OULAD Tier-1 Grouped & Temporal Validation Trainer (Phase 7.5.4 Stage S4).

Reuses Stage S3's OuladTier1FeaturePipeline and Dual-Track splitters without duplicating
feature engineering or demographic exclusions:
- OD-01: Multi-horizon evaluation at T28, T56 (primary), and T84.
- OD-02: Pre-cutoff withdrawal sensitivity analysis using pre_cutoff_withdrawn_t*.parquet.
- OD-03: Binary target evaluation + disaggregated Fail vs post-cutoff Withdrawn metrics.
- OD-04: Zero protected demographic features (enforced by S3 pipeline).
- OD-05: Track A (80/20 + 5-fold StratifiedGroupKFold by id_student) + Track B (2013->2014B->2014J
         full, strict student-disjoint, and CCC cold-start subgroup breakdown).
- OD-06: Exports offline research release to models/releases/v1.2.0/ while keeping
         models/releases/latest.txt locked at v1.1.0.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.features.oulad_tier1_pipeline import (
    CUTOFF_HORIZONS,
    EXCLUDED_BLOCKLIST,
    OuladTier1FeaturePipeline,
    compute_sha256,
    engineer_tier1_features,
    get_track_a_inner_folds,
    split_track_a_grouped,
    split_track_b_chronological,
)

DEFAULT_DATA_DIR = Path("data/processed/oulad_canonical")
DEFAULT_RELEASE_DIR = Path("models/releases/v1.2.0")
DEFAULT_REPORT_DIR = Path("reports/oulad_v1_2_0")
LATEST_RELEASE_PTR = Path("models/releases/latest.txt")
RANDOM_STATE = 42


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute discrimination and calibration metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob_arr >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred)), 6),
        "brier": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 6),
        "ece": round(compute_ece(y_true_arr, y_prob_arr), 6),
        "n": int(len(y_true_arr)),
        "positive_rate": round(float(np.mean(y_true_arr)), 6) if len(y_true_arr) > 0 else 0.0,
    }


def student_clustered_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    student_ids: np.ndarray,
    threshold: float = 0.5,
    n_boot: int = 400,
    seed: int = RANDOM_STATE,
) -> Dict[str, Dict[str, float]]:
    """Compute 95% student-clustered bootstrap CIs by resampling unique id_student clusters."""
    rng = np.random.default_rng(seed)
    df_tmp = pd.DataFrame({
        "id_student": np.asarray(student_ids),
        "y_true": np.asarray(y_true, dtype=int),
        "y_prob": np.asarray(y_prob, dtype=float),
    })
    groups = [grp[["y_true", "y_prob"]].to_numpy() for _, grp in df_tmp.groupby("id_student", sort=True)]
    n_clusters = len(groups)

    metrics_keys = ("roc_auc", "pr_auc", "f1", "balanced_accuracy", "brier")
    boot_vals: Dict[str, List[float]] = {k: [] for k in metrics_keys}

    for _ in range(n_boot):
        sampled_idx = rng.integers(0, n_clusters, size=n_clusters)
        sampled = np.vstack([groups[i] for i in sampled_idx])
        yt = sampled[:, 0].astype(int)
        yp = sampled[:, 1]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_classification_metrics(yt, yp, threshold=threshold)
        for k in metrics_keys:
            boot_vals[k].append(m[k])

    point = compute_classification_metrics(y_true, y_prob, threshold=threshold)
    cis: Dict[str, Dict[str, float]] = {}
    for k in metrics_keys:
        arr = np.asarray(boot_vals[k], dtype=float)
        cis[k] = {
            "point": point[k],
            "ci_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci_high": round(float(np.percentile(arr, 97.5)), 6),
        }
    return cis


def _fit_oof_calibrator_and_threshold(
    oof_y: np.ndarray,
    oof_probs: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Fit Platt & Isotonic calibrators strictly on OOF predictions, choose better Brier, and tune F1 threshold."""
    oof_probs_clip = np.clip(oof_probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(oof_probs_clip / (1.0 - oof_probs_clip)).reshape(-1, 1)

    platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=RANDOM_STATE)
    platt.fit(logits, oof_y)
    p_platt = platt.predict_proba(logits)[:, 1]
    brier_platt = float(brier_score_loss(oof_y, p_platt))

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_probs_clip, oof_y)
    p_iso = iso.predict(oof_probs_clip)
    brier_iso = float(brier_score_loss(oof_y, p_iso))

    if brier_platt <= brier_iso:
        cal_method = "platt"
        cal_obj: Any = platt
        cal_probs = p_platt
    else:
        cal_method = "isotonic"
        cal_obj = iso
        cal_probs = p_iso

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.25, 0.70, 46):
        score = float(f1_score(oof_y, (cal_probs >= thr).astype(int), zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(thr, 4))

    bundle = {
        "method": cal_method,
        "calibrator": cal_obj,
        "threshold": best_thr,
        "oof_brier_platt": round(brier_platt, 6),
        "oof_brier_isotonic": round(brier_iso, 6),
        "oof_f1_at_threshold": round(best_f1, 6),
    }
    return bundle, cal_probs


def apply_calibrator(cal_bundle: Dict[str, Any], raw_probs: np.ndarray) -> np.ndarray:
    """Apply fitted OOF calibrator to raw model probabilities."""
    p = np.clip(np.asarray(raw_probs, dtype=float), 1e-6, 1.0 - 1e-6)
    if cal_bundle["method"] == "platt":
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return np.clip(cal_bundle["calibrator"].predict_proba(logits)[:, 1], 0.0, 1.0)
    return np.clip(cal_bundle["calibrator"].predict(p), 0.0, 1.0)


def _get_candidate_models() -> Dict[str, Any]:
    """Return deterministic single-threaded Tier-1 candidate models (R-S4-02 safe)."""
    return {
        "logistic_regression": LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "catboost": CatBoostClassifier(
            iterations=250,
            learning_rate=0.05,
            depth=6,
            random_seed=RANDOM_STATE,
            thread_count=1,
            verbose=0,
        ),
    }


def _disaggregate_outcomes(
    df: pd.DataFrame,
    cal_probs: np.ndarray,
    threshold: float,
) -> Dict[str, Dict[str, float]]:
    """Compute disaggregated detection rate and mean predicted risk per final_result (OD-03)."""
    y_pred = (cal_probs >= threshold).astype(int)
    out: Dict[str, Dict[str, float]] = {}
    for outcome in ("Fail", "Withdrawn", "Pass", "Distinction"):
        mask = (df["final_result"] == outcome).values
        cnt = int(np.sum(mask))
        if cnt == 0:
            out[outcome] = {"count": 0, "flagged_rate": 0.0, "mean_risk_prob": 0.0}
        else:
            out[outcome] = {
                "count": cnt,
                "flagged_rate": round(float(np.mean(y_pred[mask])), 6),
                "mean_risk_prob": round(float(np.mean(cal_probs[mask])), 6),
            }
    return out


def _evaluate_horizon(
    t_cut: int,
    data_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any] | None]:
    """Train and evaluate Track A & Track B for a single horizon t_cut."""
    df = pd.read_parquet(data_dir / f"tier1_features_t{t_cut}.parquet")
    pre_raw = pd.read_parquet(data_dir / f"pre_cutoff_withdrawn_t{t_cut}.parquet")
    pre_df = engineer_tier1_features(pre_raw, t_cut=t_cut)

    # --- TRACK A: 80/20 Student-Grouped Holdout + 5-fold Inner CV ---
    track_a = split_track_a_grouped(df)
    tr_a, te_a = track_a["train"], track_a["test"]
    y_tr_a = tr_a["is_at_risk"].to_numpy(dtype=int)
    y_te_a = te_a["is_at_risk"].to_numpy(dtype=int)
    inner_folds = get_track_a_inner_folds(tr_a, n_splits=5)

    candidates = _get_candidate_models()
    oof_by_model: Dict[str, np.ndarray] = {
        name: np.zeros(len(tr_a), dtype=float) for name in candidates
    }

    for tr_idx, val_idx in inner_folds:
        fold_pipe = OuladTier1FeaturePipeline(t_cut=t_cut)
        X_f_tr = fold_pipe.fit_transform(tr_a.iloc[tr_idx])
        X_f_va = fold_pipe.transform(tr_a.iloc[val_idx])
        y_f_tr = y_tr_a[tr_idx]

        for name, est in candidates.items():
            clf = clone(est)
            clf.fit(X_f_tr, y_f_tr)
            oof_by_model[name][val_idx] = clf.predict_proba(X_f_va)[:, 1]

    cv_scores = {
        name: compute_classification_metrics(y_tr_a, oof_p)
        for name, oof_p in oof_by_model.items()
    }
    best_name = max(cv_scores.keys(), key=lambda k: (cv_scores[k]["roc_auc"], -cv_scores[k]["brier"]))
    best_oof_raw = oof_by_model[best_name]
    cal_bundle_a, _ = _fit_oof_calibrator_and_threshold(y_tr_a, best_oof_raw)
    thr_a = cal_bundle_a["threshold"]

    # Refit best model & pipeline on full Track A 80% training set
    pipe_a = OuladTier1FeaturePipeline(t_cut=t_cut)
    X_tr_a = pipe_a.fit_transform(tr_a)
    X_te_a = pipe_a.transform(te_a)
    best_clf_a = clone(candidates[best_name])
    best_clf_a.fit(X_tr_a, y_tr_a)

    raw_te_a = best_clf_a.predict_proba(X_te_a)[:, 1]
    cal_te_a = apply_calibrator(cal_bundle_a, raw_te_a)
    track_a_ci = student_clustered_bootstrap_ci(
        y_te_a, cal_te_a, te_a["id_student"].to_numpy(), threshold=thr_a
    )
    track_a_disagg = _disaggregate_outcomes(te_a, cal_te_a, threshold=thr_a)

    # Pre-cutoff withdrawal sensitivity (OD-02)
    X_pre = pipe_a.transform(pre_df)
    raw_pre = best_clf_a.predict_proba(X_pre)[:, 1]
    cal_pre = apply_calibrator(cal_bundle_a, raw_pre)
    y_pre = pre_df["is_at_risk"].to_numpy(dtype=int)
    pre_sensitivity = {
        "pre_cutoff_rows": int(len(pre_df)),
        "pre_cutoff_at_risk_rate": round(float(np.mean(y_pre)), 6),
        "pre_cutoff_flagged_rate": round(float(np.mean(cal_pre >= thr_a)), 6),
        "pre_cutoff_mean_risk_prob": round(float(np.mean(cal_pre)), 6),
        "combined_holdout_plus_pre_metrics": compute_classification_metrics(
            np.concatenate([y_te_a, y_pre]),
            np.concatenate([cal_te_a, cal_pre]),
            threshold=thr_a,
        ),
    }

    # --- TRACK B: Chronological 2013B+2013J -> 2014B -> 2014J ---
    track_b = split_track_b_chronological(df)
    tr_b = track_b["train"]
    y_tr_b = tr_b["is_at_risk"].to_numpy(dtype=int)
    pipe_b = OuladTier1FeaturePipeline(t_cut=t_cut)
    X_tr_b = pipe_b.fit_transform(tr_b)

    # Fit OOF calibrator strictly within 2013 training presentations
    inner_b = get_track_a_inner_folds(tr_b, n_splits=5)
    oof_b = np.zeros(len(tr_b), dtype=float)
    for f_tr, f_va in inner_b:
        fp = OuladTier1FeaturePipeline(t_cut=t_cut)
        X_fb_tr = fp.fit_transform(tr_b.iloc[f_tr])
        X_fb_va = fp.transform(tr_b.iloc[f_va])
        fc = clone(candidates[best_name])
        fc.fit(X_fb_tr, y_tr_b[f_tr])
        oof_b[f_va] = fc.predict_proba(X_fb_va)[:, 1]
    cal_bundle_b, _ = _fit_oof_calibrator_and_threshold(y_tr_b, oof_b)
    thr_b = cal_bundle_b["threshold"]

    clf_b = clone(candidates[best_name])
    clf_b.fit(X_tr_b, y_tr_b)

    track_b_eval: Dict[str, Any] = {
        "model": best_name,
        "threshold": thr_b,
    }
    for split_key in ("val_full", "val_disjoint", "test_full", "test_disjoint"):
        sub_df = track_b[split_key]
        X_sub = pipe_b.transform(sub_df)
        p_sub = apply_calibrator(cal_bundle_b, clf_b.predict_proba(X_sub)[:, 1])
        y_sub = sub_df["is_at_risk"].to_numpy(dtype=int)
        m_sub = compute_classification_metrics(y_sub, p_sub, threshold=thr_b)
        if split_key in ("test_full", "test_disjoint"):
            m_sub["bootstrap_95_ci"] = student_clustered_bootstrap_ci(
                y_sub, p_sub, sub_df["id_student"].to_numpy(), threshold=thr_b
            )
            if split_key == "test_disjoint":
                track_b_eval["test_disjoint_disaggregated"] = _disaggregate_outcomes(
                    sub_df, p_sub, threshold=thr_b
                )
        # CCC cold-start vs known-module subgroup breakdown
        ccc_mask = (sub_df["code_module"] == "CCC").to_numpy()
        known_mask = ~ccc_mask
        m_sub["ccc_cold_start"] = compute_classification_metrics(y_sub[ccc_mask], p_sub[ccc_mask], threshold=thr_b)
        m_sub["known_modules"] = compute_classification_metrics(y_sub[known_mask], p_sub[known_mask], threshold=thr_b)
        track_b_eval[split_key] = m_sub

    horizon_report = {
        "cutoff_day": t_cut,
        "best_model": best_name,
        "track_a_cv_candidates": cv_scores,
        "track_a_holdout": {
            "threshold": thr_a,
            "calibration_method": cal_bundle_a["method"],
            "metrics_with_95_ci": track_a_ci,
            "disaggregated_outcomes": track_a_disagg,
        },
        "track_b_chronological": track_b_eval,
        "pre_cutoff_withdrawal_sensitivity": pre_sensitivity,
    }

    primary_bundle = None
    if t_cut == 56:
        rng_bg = np.random.default_rng(RANDOM_STATE)
        bg_idx = rng_bg.choice(len(X_tr_a), size=min(200, len(X_tr_a)), replace=False)
        primary_bundle = {
            "best_model": best_clf_a,
            "best_model_name": best_name,
            "preprocessing_pipeline": pipe_a,
            "calibrator_and_threshold": cal_bundle_a,
            "shap_background": X_tr_a[np.sort(bg_idx)],
            "track_a_holdout_predictions": pd.DataFrame({
                "code_module": te_a["code_module"].to_numpy(),
                "code_presentation": te_a["code_presentation"].to_numpy(),
                "id_student": te_a["id_student"].to_numpy(),
                "final_result": te_a["final_result"].to_numpy(),
                "is_at_risk": y_te_a,
                "pred_prob": cal_te_a,
                "pred_label": (cal_te_a >= thr_a).astype(int),
            }),
        }

    return horizon_report, primary_bundle


def run_stage_s4_training(
    data_dir: Path = DEFAULT_DATA_DIR,
    release_dir: Path = DEFAULT_RELEASE_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    latest_ptr: Path = LATEST_RELEASE_PTR,
) -> Dict[str, Any]:
    """Execute full Stage S4 training across T28/T56/T84, export v1.2.0 offline release & reports."""
    if latest_ptr.exists() and latest_ptr.read_text(encoding="utf-8").strip() != "v1.1.0":
        raise AssertionError(f"Expected {latest_ptr} to be 'v1.1.0' before S4 execution.")

    release_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    all_horizons: Dict[str, Any] = {}
    primary_bundle: Dict[str, Any] | None = None

    for t_cut in CUTOFF_HORIZONS:
        h_rep, bundle = _evaluate_horizon(t_cut, data_dir=data_dir)
        all_horizons[f"T{t_cut}"] = h_rep
        if bundle is not None:
            primary_bundle = bundle

    assert primary_bundle is not None, "Day 56 primary bundle was not generated."

    # Export v1.2.0 offline research bundle (5 artifacts)
    model_path = release_dir / "best_model.joblib"
    pipe_path = release_dir / "preprocessing_pipeline.joblib"
    cal_path = release_dir / "calibrator_and_threshold.joblib"
    bg_path = release_dir / "shap_background.npy"
    manifest_path = release_dir / "manifest.json"

    joblib.dump(primary_bundle["best_model"], model_path)
    joblib.dump(primary_bundle["preprocessing_pipeline"], pipe_path)
    joblib.dump(primary_bundle["calibrator_and_threshold"], cal_path)
    np.save(bg_path, primary_bundle["shap_background"])

    feature_names = list(primary_bundle["preprocessing_pipeline"].feature_names_out_)
    for blocked in EXCLUDED_BLOCKLIST:
        if blocked == "code_module":
            continue
        assert not any(blocked in f for f in feature_names), f"Blocked feature {blocked} in v1.2.0!"

    v120_manifest = {
        "release_version": "v1.2.0",
        "phase": "7.5.4-S4",
        "serving_status": "OFFLINE_RESEARCH_ONLY",
        "active_production_release": latest_ptr.read_text(encoding="utf-8").strip() if latest_ptr.exists() else "v1.1.0",
        "primary_horizon_day": 56,
        "best_model_name": primary_bundle["best_model_name"],
        "threshold": primary_bundle["calibrator_and_threshold"]["threshold"],
        "calibration_method": primary_bundle["calibrator_and_threshold"]["method"],
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "excluded_demographics": ["gender", "region", "highest_education", "imd_band", "age_band", "disability"],
        "input_t56_sha256": compute_sha256(data_dir / "tier1_features_t56.parquet"),
        "artifact_checksums_sha256": {
            "best_model.joblib": compute_sha256(model_path),
            "preprocessing_pipeline.joblib": compute_sha256(pipe_path),
            "calibrator_and_threshold.joblib": compute_sha256(cal_path),
            "shap_background.npy": compute_sha256(bg_path),
        },
    }
    manifest_path.write_text(json.dumps(v120_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Save Track A Day 56 holdout predictions for Stage S5 fairness & SHAP audit
    preds_path = report_dir / "t56_track_a_holdout_predictions.parquet"
    primary_bundle["track_a_holdout_predictions"].to_parquet(preds_path, index=False, compression="snappy")

    # Save structured evaluation reports
    summary_path = report_dir / "oulad_v1_2_0_evaluation_summary.json"
    summary_payload = {
        "phase": "7.5.4-S4",
        "release_version": "v1.2.0",
        "primary_horizon": 56,
        "horizons": all_horizons,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    horizon_rows = []
    disagg_rows = []
    for h_key, h_val in all_horizons.items():
        ta_ci = h_val["track_a_holdout"]["metrics_with_95_ci"]
        tb = h_val["track_b_chronological"]
        horizon_rows.append({
            "horizon": h_key,
            "best_model": h_val["best_model"],
            "track_a_roc_auc": ta_ci["roc_auc"]["point"],
            "track_a_roc_auc_ci_low": ta_ci["roc_auc"]["ci_low"],
            "track_a_roc_auc_ci_high": ta_ci["roc_auc"]["ci_high"],
            "track_a_pr_auc": ta_ci["pr_auc"]["point"],
            "track_a_f1": ta_ci["f1"]["point"],
            "track_a_brier": ta_ci["brier"]["point"],
            "track_b_2014B_full_auc": tb["val_full"]["roc_auc"],
            "track_b_2014B_disjoint_auc": tb["val_disjoint"]["roc_auc"],
            "track_b_2014J_full_auc": tb["test_full"]["roc_auc"],
            "track_b_2014J_disjoint_auc": tb["test_disjoint"]["roc_auc"],
            "track_b_2014J_disjoint_ccc_auc": tb["test_disjoint"]["ccc_cold_start"]["roc_auc"],
            "track_b_2014J_disjoint_known_auc": tb["test_disjoint"]["known_modules"]["roc_auc"],
            "pre_cutoff_withdrawn_rows": h_val["pre_cutoff_withdrawal_sensitivity"]["pre_cutoff_rows"],
            "pre_cutoff_flagged_rate": h_val["pre_cutoff_withdrawal_sensitivity"]["pre_cutoff_flagged_rate"],
        })
        for outcome, stats in h_val["track_a_holdout"]["disaggregated_outcomes"].items():
            disagg_rows.append({
                "horizon": h_key,
                "track": "Track_A_Holdout",
                "final_result": outcome,
                **stats,
            })

    pd.DataFrame(horizon_rows).to_csv(report_dir / "oulad_v1_2_0_horizon_metrics.csv", index=False)
    pd.DataFrame(disagg_rows).to_csv(report_dir / "oulad_v1_2_0_disaggregated_outcomes.csv", index=False)

    # Confirm latest.txt remained untouched (OD-06)
    if latest_ptr.exists() and latest_ptr.read_text(encoding="utf-8").strip() != "v1.1.0":
        raise AssertionError(f"Post-S4 violation: {latest_ptr} changed from 'v1.1.0'!")

    return summary_payload


if __name__ == "__main__":
    summary = run_stage_s4_training()
    print(json.dumps({
        "phase": summary["phase"],
        "horizons": {
            k: {
                "best_model": v["best_model"],
                "track_a_auc": v["track_a_holdout"]["metrics_with_95_ci"]["roc_auc"],
                "track_b_2014J_disjoint_auc": v["track_b_chronological"]["test_disjoint"]["roc_auc"],
                "track_b_2014J_disjoint_ccc_auc": v["track_b_chronological"]["test_disjoint"]["ccc_cold_start"]["roc_auc"],
            }
            for k, v in summary["horizons"].items()
        },
    }, indent=2))
