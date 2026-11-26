import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
)


def compute_classification_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Computes comprehensive classification metrics including balanced accuracy & weighted F1."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_at_risk": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_at_risk": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_at_risk": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }

    if y_prob is not None:
        try:
            metrics["auc_roc"] = float(roc_auc_score(y_true, y_prob))
            metrics["auc_pr"] = float(average_precision_score(y_true, y_prob))
            metrics["brier_score"] = float(brier_score_loss(y_true, y_prob))
        except Exception:
            metrics["auc_roc"] = 0.0
            metrics["auc_pr"] = 0.0
            metrics["brier_score"] = 1.0

    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    metrics["classification_report"] = classification_report(
        y_true, y_pred, target_names=["Not At-Risk", "At-Risk"], output_dict=True, zero_division=0
    )
    return metrics


def compute_early_warning_lead_time(
    weekly_risk_probs: np.ndarray,
    ground_truth_risk: np.ndarray,
    event_weeks: np.ndarray,
    threshold: float = 0.50,
) -> dict:
    """
    Computes Early-Warning Lead-Time Metric:
    Lead Time = max(0, event_week - first_week_flagged_above_threshold)
    """
    lead_times = []
    detection_rates = []
    false_alert_rates = []

    num_students, num_weeks = weekly_risk_probs.shape

    for i in range(num_students):
        is_at_risk = ground_truth_risk[i] == 1
        event_w = event_weeks[i]

        flagged_weeks = np.where(weekly_risk_probs[i] >= threshold)[0] + 1

        if len(flagged_weeks) > 0:
            first_flag_week = flagged_weeks[0]
            if is_at_risk:
                lead_time = max(0, event_w - first_flag_week)
                lead_times.append(lead_time)
                detection_rates.append(1)
            else:
                false_alert_rates.append(1)
        else:
            if is_at_risk:
                lead_times.append(0)
                detection_rates.append(0)
            else:
                false_alert_rates.append(0)

    avg_lead_time = float(np.mean(lead_times)) if lead_times else 0.0
    median_lead_time = float(np.median(lead_times)) if lead_times else 0.0
    detection_rate = float(np.mean(detection_rates)) if detection_rates else 0.0
    false_alert_rate = float(np.mean(false_alert_rates)) if false_alert_rates else 0.0

    return {
        "avg_lead_time_weeks": avg_lead_time,
        "median_lead_time_weeks": median_lead_time,
        "early_detection_rate": detection_rate,
        "false_alert_rate": false_alert_rate,
    }
