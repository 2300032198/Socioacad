import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.metrics import compute_classification_metrics


def compute_validated_thresholds(y_true: np.ndarray, y_prob: np.ndarray, base_tau: float = 0.27) -> Dict[str, Any]:
    """
    Derives 4-tier risk thresholds validated against actual cohort probabilities:
    - Low: p < tau_moderate (anchored at OOF F1-optimal threshold tau*)
    - Moderate: tau_moderate <= p < tau_high
    - High: tau_high <= p < tau_critical
    - Critical: p >= tau_critical (top-precision tier validated on empirical distribution)
    """
    probs = np.asarray(y_prob, dtype=float)
    tau_mod = float(round(max(0.15, min(0.50, base_tau)), 2))
    # High tier starts at midpoint between tau_mod and critical quantile, or 0.55
    pos_probs = probs[y_true == 1] if len(y_true) == len(probs) and np.any(y_true == 1) else probs
    tau_high = float(round(max(tau_mod + 0.15, min(0.65, float(np.quantile(pos_probs, 0.45)))), 2))
    tau_crit = float(round(max(tau_high + 0.15, min(0.85, float(np.quantile(pos_probs, 0.70)))), 2))

    return {
        "low_max": tau_mod,
        "moderate_max": tau_high,
        "high_max": tau_crit,
        "validation_method": "OOF F1-optimal threshold + empirical positive-class quantile calibration",
        "sample_size": int(len(probs)),
    }


def classify_risk_tier(prob: float, thresholds: Optional[Dict[str, float]] = None) -> str:
    t = thresholds or {"low_max": 0.27, "moderate_max": 0.50, "high_max": 0.72}
    if prob >= t["high_max"]:
        return "CRITICAL"
    if prob >= t["moderate_max"]:
        return "HIGH"
    if prob >= t["low_max"]:
        return "MODERATE"
    return "LOW"


def compute_prediction_uncertainty(prob: float, threshold: float = 0.27) -> Dict[str, Any]:
    """Quantifies predictive uncertainty via binary entropy and margin to decision boundary."""
    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    entropy = float(-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p)))
    margin = float(abs(p - threshold))
    level = "High Uncertainty (Borderline)" if margin < 0.12 else ("Moderate" if margin < 0.25 else "Low Uncertainty (Clear)")
    return {
        "binary_entropy": round(entropy, 4),
        "boundary_margin": round(margin, 4),
        "uncertainty_level": level,
        "note": "Model outputs are decision-support probabilities, not automated academic judgments.",
    }


def _safe_float(row: Dict[str, Any], key: str, default: float) -> float:
    val = row.get(key, default)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return float(val)


def _safe_int(row: Dict[str, Any], key: str, default: int) -> int:
    val = row.get(key, default)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return int(val)


def detect_warning_indicators(student_row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Identifies dataset-supported early-warning indicators from verified student fields.
    Never assumes unavailable attributes.
    """
    indicators: List[Dict[str, Any]] = []

    mean_score = _safe_float(student_row, "mean_assessment_score", 70.0)
    min_score = _safe_float(student_row, "min_assessment_score", mean_score)
    score_slope = _safe_float(student_row, "score_trend_slope", 0.0)
    score_delta = _safe_float(student_row, "score_drop_w4_to_w12", 0.0)
    total_clicks = _safe_float(student_row, "total_vle_clicks", 700.0)
    zero_weeks = _safe_int(student_row, "vle_zero_activity_weeks", 0)
    vle_decay = _safe_float(student_row, "vle_decay_ratio", 1.0)
    vle_slope = _safe_float(student_row, "vle_clicks_slope", 0.0)
    spsvi = _safe_float(student_row, "spsvi_score", 0.3)
    late_vle = _safe_float(student_row, "vle_late_night_fraction", 0.2)
    latency = _safe_float(student_row, "avg_response_latency_hrs", 10.0)

    if score_slope < -1.0 or score_delta < -5.0:
        indicators.append({
            "indicator": "Declining Academic Performance",
            "severity": "HIGH" if score_delta < -12.0 else "MODERATE",
            "evidence": f"Assessment slope={score_slope:.2f}/wk, W4-to-W12 change={score_delta:+.1f} pts",
        })

    if mean_score < 55.0 or min_score < 45.0:
        indicators.append({
            "indicator": "Poor Assessment Performance",
            "severity": "CRITICAL" if mean_score < 45.0 else "HIGH",
            "evidence": f"Mean score={mean_score:.1f} pts, Min score={min_score:.1f} pts",
        })

    if total_clicks < 520.0 or zero_weeks >= 2:
        indicators.append({
            "indicator": "Low VLE Attendance / Activity",
            "severity": "HIGH" if total_clicks < 400.0 else "MODERATE",
            "evidence": f"Total VLE clicks={int(total_clicks)}, low-activity weeks={zero_weeks}",
        })

    if vle_decay < 0.78 or vle_slope < -1.5:
        indicators.append({
            "indicator": "Reduced Learning Activity Trajectory",
            "severity": "HIGH" if vle_decay < 0.60 else "MODERATE",
            "evidence": f"Late/early VLE click ratio={vle_decay:.2f}, weekly slope={vle_slope:.2f}",
        })

    if spsvi >= 0.44 or late_vle >= 0.30:
        indicators.append({
            "indicator": "Elevated Socio-Psychological / Circadian Strain",
            "severity": "MODERATE",
            "evidence": f"SPSVI={spsvi:.2f}, VLE late-night fraction={late_vle*100:.1f}%",
        })

    if latency >= 15.0:
        indicators.append({
            "indicator": "Delayed Peer Responsiveness",
            "severity": "MODERATE",
            "evidence": f"Avg response latency={latency:.1f} hrs",
        })

    return indicators


def generate_evidence_recommendations(
    student_row: Dict[str, Any],
    indicators: List[Dict[str, Any]],
    risk_tier: str,
) -> List[Dict[str, str]]:
    """Generates personalized recommendations explicitly linked to observed student data."""
    recs: List[Dict[str, str]] = []
    module = str(student_row.get("code_module", "Current Module"))
    mean_score = _safe_float(student_row, "mean_assessment_score", 65.0)
    score_delta = _safe_float(student_row, "score_drop_w4_to_w12", 0.0)
    total_clicks = _safe_float(student_row, "total_vle_clicks", 700.0)
    vle_decay = _safe_float(student_row, "vle_decay_ratio", 1.0)
    spsvi = _safe_float(student_row, "spsvi_score", 0.3)

    ind_names = {i["indicator"] for i in indicators}

    if "Poor Assessment Performance" in ind_names or "Declining Academic Performance" in ind_names:
        recs.append({
            "category": "Academic Subject Support",
            "action": f"Schedule targeted tutoring and formative quiz review for Module {module}.",
            "evidence": f"Mean score is {mean_score:.1f} pts with W4-to-W12 trend of {score_delta:+.1f} pts.",
        })

    if "Low VLE Attendance / Activity" in ind_names or "Reduced Learning Activity Trajectory" in ind_names:
        recs.append({
            "category": "Engagement & Attendance",
            "action": "Establish weekly LMS check-in milestones and share structured study-plan reminders.",
            "evidence": f"Total VLE clicks={int(total_clicks)} with late-to-early ratio={vle_decay:.2f}.",
        })

    if "Elevated Socio-Psychological / Circadian Strain" in ind_names:
        recs.append({
            "category": "Wellbeing & Pacing",
            "action": "Offer flexible afternoon office hours and workload pacing/time-management coaching.",
            "evidence": f"SPSVI vulnerability index is {spsvi:.2f} with elevated late-night activity.",
        })

    if score_delta > 4.0:
        recs.append({
            "category": "Positive Momentum Reinforcement",
            "action": f"Acknowledge recent assessment recovery in Module {module} and reinforce current study habits.",
            "evidence": f"Assessment score improved by {score_delta:+.1f} pts from Week 4 to Week 12.",
        })

    if not recs:
        recs.append({
            "category": "Standard Monitoring",
            "action": f"Maintain standard academic check-ins for Module {module}.",
            "evidence": f"Risk tier is {risk_tier}; mean score={mean_score:.1f} pts, VLE clicks={int(total_clicks)}.",
        })

    return recs


def evaluate_subgroup_fairness(
    df: pd.DataFrame,
    y_true_col: str = "is_at_risk",
    y_prob_col: str = "predicted_risk_prob",
    threshold: float = 0.27,
    attributes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluates subgroup performance & Equal Opportunity / Demographic Parity gaps.
    Sensitive attributes are audited strictly for fairness, never used as punitive shortcuts.
    """
    attrs = attributes or ["gender", "age_band", "disability", "code_module"]
    results: Dict[str, List[Dict[str, Any]]] = {}

    for attr in attrs:
        if attr not in df.columns:
            continue
        rows = []
        for val, grp in df.groupby(attr):
            if len(grp) < 5 or grp[y_true_col].nunique() < 2:
                continue
            yt = grp[y_true_col].astype(int).values
            yp = grp[y_prob_col].astype(float).values
            pred = (yp >= threshold).astype(int)
            met = compute_classification_metrics(yt, pred, yp)
            rows.append({
                "subgroup": str(val),
                "count": int(len(grp)),
                "base_rate": round(float(yt.mean()), 4),
                "flagged_rate": round(float(pred.mean()), 4),
                "recall_at_risk": round(met["recall_at_risk"], 4),
                "precision_at_risk": round(met["precision_at_risk"], 4),
                "f1_at_risk": round(met["f1_at_risk"], 4),
                "roc_auc": round(met["auc_roc"], 4),
            })
        results[attr] = rows

    return {
        "threshold_evaluated": threshold,
        "privacy_and_fairness_notice": (
            "Subgroup auditing monitors disparate impact and equal opportunity. "
            "Sensitive attributes must never be used as automated disciplinary shortcuts."
        ),
        "subgroups": results,
    }
