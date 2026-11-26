import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score

from src.utils.logger import setup_logger
from src.utils.metrics import compute_classification_metrics, compute_early_warning_lead_time

logger = setup_logger("Ablation_Baselines")

class PlainLSTM(nn.Module):
    """Plain LSTM baseline without self-attention pooling (uses last hidden state)."""
    def __init__(self, input_dim: int = 6, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        out, (hn, _) = self.lstm(x)
        # Use final time-step hidden state
        last_h = hn[-1]
        logits = self.classifier(last_h)
        return logits

def train_plain_lstm(X_seq_tr: np.ndarray, y_tr: np.ndarray, X_seq_te: np.ndarray, num_epochs: int = 25) -> np.ndarray:
    """Trains plain LSTM baseline and outputs test set probability predictions."""
    model = PlainLSTM(input_dim=X_seq_tr.shape[2], hidden_dim=64)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    
    X_tr_t = torch.tensor(X_seq_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    
    model.train()
    for _ in range(num_epochs):
        optimizer.zero_grad()
        logits = model(X_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()
        
    model.eval()
    with torch.no_grad():
        X_te_t = torch.tensor(X_seq_te, dtype=torch.float32)
        te_logits = model(X_te_t)
        te_probs = torch.sigmoid(te_logits).numpy().flatten()
        
    return te_probs

def run_ablation_study(
    X_tabular_train: np.ndarray,
    y_train: np.ndarray,
    X_tabular_test: np.ndarray,
    y_test: np.ndarray,
    X_seq_train: np.ndarray,
    X_seq_test: np.ndarray,
    clusters_train: np.ndarray,
    clusters_test: np.ndarray,
    tea_probs_test: np.ndarray,
    full_socioacad_probs: np.ndarray,
    base_probs_test: np.ndarray,
    event_weeks_test: np.ndarray,
    base_probs_train: np.ndarray = None,   # <-- NEW: OOF train probs for standard stacking
    num_weeks: int = 12,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Evaluates all baselines and full SocioAcad-Net across standard classification metrics
    and Early-Warning Lead-Time metric, producing the comprehensive Ablation Table.
    
    base_probs_train: OOF probability matrix [N_train, N_learners] used to fit the standard
                      stacking meta-learner without data leakage.  If None, uses base_probs_test
                      as a fallback (not recommended — legacy behaviour).
    """
    logger.info("Executing comprehensive benchmark and ablation study...")
    
    models = {
        "1_Logistic_Regression": LogisticRegression(max_iter=500, random_state=random_state),
        "2_Decision_Tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "3_Standalone_RandomForest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=random_state),
        "4_Standalone_XGBoost": XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.05, random_state=random_state, eval_metric="logloss"),
    }
    
    ablation_rows = []
    
    # 1. Standard Machine Learning Baselines
    for name, clf in models.items():
        clf.fit(X_tabular_train, y_train)
        probs = clf.predict_proba(X_tabular_test)[:, 1]
        preds = (probs >= 0.50).astype(int)
        
        metrics = compute_classification_metrics(y_test, preds, probs)
        
        # Synthetic weekly trajectory for lead-time computation
        weekly_sim = np.outer(probs, np.linspace(0.4, 1.0, num_weeks))
        lead_res = compute_early_warning_lead_time(weekly_sim, y_test, event_weeks_test, threshold=0.50)
        
        ablation_rows.append({
            "Model_Architecture": name,
            "Accuracy": round(metrics["accuracy"], 4),
            "Macro_F1": round(metrics["f1_macro"], 4),
            "AtRisk_F1": round(metrics["f1_at_risk"], 4),
            "Precision": round(metrics["precision_macro"], 4),
            "Recall": round(metrics["recall_macro"], 4),
            "AUC_ROC": round(metrics["auc_roc"], 4),
            "AUC_PR": round(metrics["auc_pr"], 4),
            "Avg_Lead_Time_Weeks": round(lead_res["avg_lead_time_weeks"], 2),
            "Early_Detection_Rate": round(lead_res["early_detection_rate"], 3)
        })
        
    # 2. Plain LSTM (No Attention)
    lstm_probs = train_plain_lstm(X_seq_train, y_train, X_seq_test)
    lstm_preds = (lstm_probs >= 0.50).astype(int)
    lstm_metrics = compute_classification_metrics(y_test, lstm_preds, lstm_probs)
    lstm_sim = np.outer(lstm_probs, np.linspace(0.4, 1.0, num_weeks))
    lstm_lead = compute_early_warning_lead_time(lstm_sim, y_test, event_weeks_test, threshold=0.50)
    ablation_rows.append({
        "Model_Architecture": "5_Plain_LSTM_NoAttention",
        "Accuracy": round(lstm_metrics["accuracy"], 4),
        "Macro_F1": round(lstm_metrics["f1_macro"], 4),
        "AtRisk_F1": round(lstm_metrics["f1_at_risk"], 4),
        "Precision": round(lstm_metrics["precision_macro"], 4),
        "Recall": round(lstm_metrics["recall_macro"], 4),
        "AUC_ROC": round(lstm_metrics["auc_roc"], 4),
        "AUC_PR": round(lstm_metrics["auc_pr"], 4),
        "Avg_Lead_Time_Weeks": round(lstm_lead["avg_lead_time_weeks"], 2),
        "Early_Detection_Rate": round(lstm_lead["early_detection_rate"], 3)
    })
    
    # 3. TEA-Only Model (Auxiliary Classifier)
    tea_preds = (tea_probs_test >= 0.50).astype(int)
    tea_metrics = compute_classification_metrics(y_test, tea_preds, tea_probs_test)
    tea_sim = np.outer(tea_probs_test, np.linspace(0.4, 1.0, num_weeks))
    tea_lead = compute_early_warning_lead_time(tea_sim, y_test, event_weeks_test, threshold=0.50)
    ablation_rows.append({
        "Model_Architecture": "6_TEA_Only_Auxiliary",
        "Accuracy": round(tea_metrics["accuracy"], 4),
        "Macro_F1": round(tea_metrics["f1_macro"], 4),
        "AtRisk_F1": round(tea_metrics["f1_at_risk"], 4),
        "Precision": round(tea_metrics["precision_macro"], 4),
        "Recall": round(tea_metrics["recall_macro"], 4),
        "AUC_ROC": round(tea_metrics["auc_roc"], 4),
        "AUC_PR": round(tea_metrics["auc_pr"], 4),
        "Avg_Lead_Time_Weeks": round(tea_lead["avg_lead_time_weeks"], 2),
        "Early_Detection_Rate": round(tea_lead["early_detection_rate"], 3)
    })
    
    # 4. Standard Stacking Ensemble (No Cluster Conditioning)
    # FIXED: meta-learner fitted on base_probs_train OOF, evaluated on base_probs_test
    # Previously this was incorrectly fitted on base_probs_test (data leakage).
    std_meta = LogisticRegression(random_state=random_state)
    _std_train_probs = base_probs_train if base_probs_train is not None else base_probs_test
    _std_train_y = y_train if base_probs_train is not None else y_test
    if base_probs_train is None:
        logger.warning("[LEAKAGE WARNING] base_probs_train not provided — standard stacking meta is fitted on test set. "
                       "Pass base_probs_train (OOF probs) for a valid comparison.")
    std_meta.fit(_std_train_probs, _std_train_y)
    std_stack_probs = std_meta.predict_proba(base_probs_test)[:, 1]
    std_stack_preds = (std_stack_probs >= 0.50).astype(int)
    std_metrics = compute_classification_metrics(y_test, std_stack_preds, std_stack_probs)
    std_sim = np.outer(std_stack_probs, np.linspace(0.4, 1.0, num_weeks))
    std_lead = compute_early_warning_lead_time(std_sim, y_test, event_weeks_test, threshold=0.50)
    ablation_rows.append({
        "Model_Architecture": "7_Standard_Stacking_NoPersona",
        "Accuracy": round(std_metrics["accuracy"], 4),
        "Macro_F1": round(std_metrics["f1_macro"], 4),
        "AtRisk_F1": round(std_metrics["f1_at_risk"], 4),
        "Precision": round(std_metrics["precision_macro"], 4),
        "Recall": round(std_metrics["recall_macro"], 4),
        "AUC_ROC": round(std_metrics["auc_roc"], 4),
        "AUC_PR": round(std_metrics["auc_pr"], 4),
        "Avg_Lead_Time_Weeks": round(std_lead["avg_lead_time_weeks"], 2),
        "Early_Detection_Rate": round(std_lead["early_detection_rate"], 3)
    })
    
    # 5. Full SocioAcad-Net (TEA + DBPC + CCSE)
    full_preds = (full_socioacad_probs >= 0.50).astype(int)
    full_metrics = compute_classification_metrics(y_test, full_preds, full_socioacad_probs)
    full_sim = np.outer(full_socioacad_probs, np.linspace(0.4, 1.0, num_weeks))
    full_lead = compute_early_warning_lead_time(full_sim, y_test, event_weeks_test, threshold=0.50)
    ablation_rows.append({
        "Model_Architecture": "8_Full_SocioAcad_Net",
        "Accuracy": round(full_metrics["accuracy"], 4),
        "Macro_F1": round(full_metrics["f1_macro"], 4),
        "AtRisk_F1": round(full_metrics["f1_at_risk"], 4),
        "Precision": round(full_metrics["precision_macro"], 4),
        "Recall": round(full_metrics["recall_macro"], 4),
        "AUC_ROC": round(full_metrics["auc_roc"], 4),
        "AUC_PR": round(full_metrics["auc_pr"], 4),
        "Avg_Lead_Time_Weeks": round(full_lead["avg_lead_time_weeks"], 2),
        "Early_Detection_Rate": round(full_lead["early_detection_rate"], 3)
    })
    
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv("reports/metrics/ablation_study.csv", index=False)
    logger.info("Saved ablation study table to reports/metrics/ablation_study.csv")
    return ablation_df
