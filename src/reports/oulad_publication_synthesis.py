"""Track A Publication Synthesis for Frozen OULAD v1.2.0 Evidence (Phase 7.5.5 Stage P5-S2A).

Reads frozen reports/oulad_v1_2_0/* and models/releases/v1.2.0/* strictly read-only,
writing publication-ready CSV/LaTeX tables, high-DPI figures, and provenance manifest
into reports/oulad_v1_2_0_publication/ without modifying any original experimental artifacts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_socioacad")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.features.oulad_tier1_pipeline import compute_sha256

DEFAULT_SOURCE_REPORT_DIR = Path("reports/oulad_v1_2_0")
DEFAULT_PUB_DIR = Path("reports/oulad_v1_2_0_publication")

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}


def _to_latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    """Render a clean booktabs-style LaTeX table without extra dependencies."""
    latex_body = df.to_latex(index=False, escape=True, float_format="%.4f")
    return (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{latex_body}"
        "\\end{table}\n"
    )


def build_publication_outputs(
    source_dir: Path = DEFAULT_SOURCE_REPORT_DIR,
    pub_dir: Path = DEFAULT_PUB_DIR,
) -> Dict[str, Any]:
    """Generate all P5-S2A CSV/LaTeX tables, figures, and provenance manifest."""
    tables_dir = pub_dir / "tables"
    figures_dir = pub_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summary_path = source_dir / "oulad_v1_2_0_evaluation_summary.json"
    horizon_csv_path = source_dir / "oulad_v1_2_0_horizon_metrics.csv"
    disagg_csv_path = source_dir / "oulad_v1_2_0_disaggregated_outcomes.csv"
    preds_path = source_dir / "t56_track_a_holdout_predictions.parquet"
    shap_path = source_dir / "shap_global_importance.csv"
    fairness_path = source_dir / "fairness_audit.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    horizon_df = pd.read_csv(horizon_csv_path)
    disagg_df = pd.read_csv(disagg_csv_path)
    preds_df = pd.read_parquet(preds_path)
    shap_df = pd.read_csv(shap_path)
    fairness = json.loads(fairness_path.read_text(encoding="utf-8"))

    # --- Table 1: Four-Model Track A 5-Fold OOF Ablation (T28, T56, T84) ---
    ablation_rows: List[Dict[str, Any]] = []
    for h_key in ("T28", "T56", "T84"):
        candidates = summary["horizons"][h_key]["track_a_cv_candidates"]
        for m_key in ("logistic_regression", "lightgbm", "xgboost", "catboost"):
            m_vals = candidates[m_key]
            ablation_rows.append({
                "horizon": h_key,
                "model": MODEL_DISPLAY_NAMES[m_key],
                "roc_auc": m_vals["roc_auc"],
                "pr_auc": m_vals["pr_auc"],
                "f1": m_vals["f1"],
                "balanced_accuracy": m_vals["balanced_accuracy"],
                "brier": m_vals["brier"],
                "ece": m_vals["ece"],
                "n_oof": m_vals["n"],
            })
    t1_df = pd.DataFrame(ablation_rows)
    t1_csv = tables_dir / "table1_track_a_4model_ablation.csv"
    t1_tex = tables_dir / "table1_track_a_4model_ablation.tex"
    t1_df.to_csv(t1_csv, index=False)
    t1_tex.write_text(
        _to_latex_table(
            t1_df,
            "Track A 5-Fold StratifiedGroupKFold OOF Model Comparison Across Horizons (OULAD Tier-1)",
            "tab:track_a_ablation",
        ),
        encoding="utf-8",
    )

    # --- Table 2: Multi-Horizon CatBoost Summary (Track A Holdout + 95% CI & Track B) ---
    t2_csv = tables_dir / "table2_multi_horizon_catboost_summary.csv"
    t2_tex = tables_dir / "table2_multi_horizon_catboost_summary.tex"
    horizon_df.to_csv(t2_csv, index=False)
    t2_compact = horizon_df[[
        "horizon", "best_model", "track_a_roc_auc", "track_a_roc_auc_ci_low",
        "track_a_roc_auc_ci_high", "track_a_pr_auc", "track_a_brier",
        "track_b_2014J_disjoint_auc", "track_b_2014J_disjoint_ccc_auc",
    ]]
    t2_tex.write_text(
        _to_latex_table(
            t2_compact,
            "Multi-Horizon CatBoost Holdout Performance (Track A 95\\% Student-Clustered CI \\& Track B Disjoint)",
            "tab:multi_horizon_summary",
        ),
        encoding="utf-8",
    )

    # --- Table 3: Disaggregated Outcomes (Fail vs Post-Cutoff Withdrawn vs Pass/Distinction) ---
    t3_csv = tables_dir / "table3_disaggregated_outcomes.csv"
    t3_tex = tables_dir / "table3_disaggregated_outcomes.tex"
    disagg_df.to_csv(t3_csv, index=False)
    t3_tex.write_text(
        _to_latex_table(
            disagg_df,
            "Track A Holdout Disaggregated Detection Rates by Final Result",
            "tab:disaggregated_outcomes",
        ),
        encoding="utf-8",
    )

    # --- Table 4: Subgroup Fairness Summary (Day 56 Holdout, n=5,305) ---
    fairness_rows = []
    for attr, obj in fairness["attributes"].items():
        fairness_rows.append({
            "protected_attribute": attr,
            "subgroups": obj["subgroup_count"],
            "min_subgroup_n": obj["min_subgroup_n"],
            "total_rows": obj["total_rows_audited"],
            "max_tpr_gap": obj["max_tpr_gap"],
            "max_fpr_gap": obj["max_fpr_gap"],
            "max_demographic_parity_gap": obj["max_demographic_parity_gap"],
        })
    t4_df = pd.DataFrame(fairness_rows)
    t4_csv = tables_dir / "table4_subgroup_fairness_summary.csv"
    t4_tex = tables_dir / "table4_subgroup_fairness_summary.tex"
    t4_df.to_csv(t4_csv, index=False)
    t4_tex.write_text(
        _to_latex_table(
            t4_df,
            "Post-Hoc Day 56 Subgroup Fairness Disparity Summary (v1.2.0 Holdout, n=5,305)",
            "tab:subgroup_fairness",
        ),
        encoding="utf-8",
    )

    # --- Figure 1: Day 56 ROC & PR Curves ---
    y_true = preds_df["is_at_risk"].to_numpy(dtype=int)
    y_prob = preds_df["pred_prob"].to_numpy(dtype=float)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)
    pr_val = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200)
    axes[0].plot(fpr, tpr, lw=2, color="#1f77b4", label=f"CatBoost v1.2.0 (AUC = {auc_val:.4f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Day 56 Track A Holdout ROC Curve (n=5,305)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(rec, prec, lw=2, color="#d62728", label=f"CatBoost v1.2.0 (PR-AUC = {pr_val:.4f})")
    axes[1].axhline(float(np.mean(y_true)), ls="--", color="gray", lw=1, label=f"Baseline = {np.mean(y_true):.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Day 56 Track A Holdout Precision-Recall Curve")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    f1_path = figures_dir / "fig1_day56_roc_pr_curves.png"
    fig.savefig(f1_path, dpi=200)
    plt.close(fig)

    # --- Figure 2: Day 56 Calibration Curve & Risk Distribution ---
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=200)
    axes[0].plot(prob_pred, prob_true, marker="o", lw=2, color="#2ca02c", label="Isotonic Calibrated v1.2.0")
    axes[0].plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="Perfect Calibration")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed At-Risk Fraction")
    axes[0].set_title("Day 56 Calibration Reliability Diagram")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    axes[1].hist(y_prob[y_true == 0], bins=25, alpha=0.6, color="#1f77b4", label="Pass / Distinction")
    axes[1].hist(y_prob[y_true == 1], bins=25, alpha=0.6, color="#d62728", label="Fail / Post-Cutoff Withdrawn")
    axes[1].axvline(0.36, color="black", ls="--", lw=1.5, label="Threshold = 0.36")
    axes[1].set_xlabel("Calibrated Risk Probability")
    axes[1].set_ylabel("Student Count")
    axes[1].set_title("Day 56 Predicted Risk Distribution")
    axes[1].legend(loc="upper center")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    f2_path = figures_dir / "fig2_day56_calibration_curve.png"
    fig.savefig(f2_path, dpi=200)
    plt.close(fig)

    # --- Figure 3: Day 56 Global SHAP Top-15 Academic+VLE Features ---
    top15 = shap_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=200)
    ax.barh(top15["feature_name"], top15["mean_abs_shap"], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    ax.set_title("Day 56 v1.2.0 Global SHAP Importance (Top 15 Academic+VLE Features)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    f3_path = figures_dir / "fig3_day56_global_shap_top15.png"
    fig.savefig(f3_path, dpi=200)
    plt.close(fig)

    # --- Figure 4: Subgroup Fairness Parity Gaps ---
    x = np.arange(len(t4_df))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    ax.bar(x - w, t4_df["max_tpr_gap"], width=w, label="Max TPR Gap")
    ax.bar(x, t4_df["max_fpr_gap"], width=w, label="Max FPR Gap")
    ax.bar(x + w, t4_df["max_demographic_parity_gap"], width=w, label="Max Demographic Parity Gap")
    ax.set_xticks(x)
    ax.set_xticklabels(t4_df["protected_attribute"], rotation=20, ha="right")
    ax.set_ylabel("Disparity Gap (Max - Min Subgroup Rate)")
    ax.set_title("Day 56 Post-Hoc Subgroup Fairness Gaps Across 6 Protected Attributes")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    f4_path = figures_dir / "fig4_day56_fairness_gaps.png"
    fig.savefig(f4_path, dpi=200)
    plt.close(fig)

    output_files = [
        t1_csv, t1_tex, t2_csv, t2_tex, t3_csv, t3_tex, t4_csv, t4_tex,
        f1_path, f2_path, f3_path, f4_path,
    ]
    manifest = {
        "phase": "7.5.5-P5-S2A",
        "evidence_provenance": {
            "track_a_4model_ablation": "reports/oulad_v1_2_0/oulad_v1_2_0_evaluation_summary.json (5-fold StratifiedGroupKFold OOF)",
            "multi_horizon_catboost": "reports/oulad_v1_2_0/oulad_v1_2_0_horizon_metrics.csv",
            "day56_curves": "reports/oulad_v1_2_0/t56_track_a_holdout_predictions.parquet (n=5,305)",
            "global_shap": "reports/oulad_v1_2_0/shap_global_importance.csv (49 Academic+VLE features)",
            "subgroup_fairness": "reports/oulad_v1_2_0/fairness_audit.json (6 protected attributes, 0 PII)",
        },
        "input_checksums_sha256": {
            p.name: compute_sha256(p)
            for p in (summary_path, horizon_csv_path, disagg_csv_path, preds_path, shap_path, fairness_path)
        },
        "output_checksums_sha256": {
            str(p.relative_to(pub_dir)): compute_sha256(p) for p in output_files
        },
    }
    manifest_path = pub_dir / "publication_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    res = build_publication_outputs()
    print(json.dumps({
        "phase": res["phase"],
        "outputs_generated": len(res["output_checksums_sha256"]),
        "output_files": sorted(res["output_checksums_sha256"].keys()),
    }, indent=2))
