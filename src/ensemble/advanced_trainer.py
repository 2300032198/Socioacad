import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.attention.dl_models import fit_predict_sequence_model, fit_predict_tabular_mlp
from src.explain.alerting import generate_student_alert_summary
from src.explain.shap_explainer import SocioAcadSHAPExplainer
from src.features.pipeline import StudentFeaturePipeline
from src.features.preprocessor import engineer_multimodal_features
from src.features.sequence_builder import build_student_sequence_tensors
from src.utils.logger import setup_logger
from src.utils.metrics import compute_classification_metrics
from src.utils.model_registry import ExperimentRegistry, compute_file_sha256, save_production_bundle

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

logger = setup_logger("Advanced_Trainer")


def optimize_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_recall: float = 0.70) -> Tuple[float, float]:
    """Sweeps decision threshold on OOF calibrated probabilities to maximize At-Risk F1."""
    best_t = 0.50
    best_f1 = -1.0
    for t in np.arange(0.20, 0.71, 0.01):
        preds = (y_prob >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if rec >= min_recall and f1 > best_f1:
            best_f1 = f1
            best_t = float(round(t, 2))
    if best_f1 < 0:
        for t in np.arange(0.20, 0.71, 0.01):
            preds = (y_prob >= t).astype(int)
            tp = int(np.sum((preds == 1) & (y_true == 1)))
            fp = int(np.sum((preds == 1) & (y_true == 0)))
            fn = int(np.sum((preds == 0) & (y_true == 1)))
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(round(t, 2))
    return best_t, float(best_f1)


def _make_ml_candidates(pos_weight: float, seed: int = 42) -> Dict[str, Any]:
    return {
        "Logistic_Regression": LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed),
        "Decision_Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=seed),
        "Random_Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
        "Extra_Trees": ExtraTreesClassifier(n_estimators=200, max_depth=10, class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
        "SVM_RBF": SVC(kernel="rbf", C=1.5, probability=True, class_weight="balanced", random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance"),
        "Gradient_Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=180, max_depth=5, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=seed, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=180, max_depth=5, learning_rate=0.05, class_weight="balanced", random_state=seed, verbose=-1, n_jobs=-1),
        "CatBoost": CatBoostClassifier(iterations=250, depth=5, learning_rate=0.05, auto_class_weights="Balanced", random_seed=seed, verbose=0),
    }


def _optuna_tune_model(
    model_name: str,
    X_dev_df: pd.DataFrame,
    y_dev: np.ndarray,
    pos_weight: float,
    n_trials: int = 12,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[Dict[str, Any], float]:
    """Tunes hyperparameters on 5-fold Stratified CV maximizing At-Risk F1 + PR-AUC."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_dev_df, y_dev))

    # Precompute fold-local transformed arrays so Optuna runs fast without leakage
    fold_arrays = []
    for tr_i, val_i in folds:
        pipe = StudentFeaturePipeline(use_scaler=True, winsorize=True)
        X_tr_f = pipe.fit_transform(X_dev_df.iloc[tr_i])
        X_val_f = pipe.transform(X_dev_df.iloc[val_i])
        fold_arrays.append((X_tr_f, y_dev[tr_i], X_val_f, y_dev[val_i]))

    def objective(trial: optuna.Trial) -> float:
        if model_name == "XGBoost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0),
                "scale_pos_weight": pos_weight,
                "eval_metric": "logloss",
                "random_state": seed,
                "n_jobs": -1,
            }
            cls = XGBClassifier
        elif model_name == "LightGBM":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "class_weight": "balanced",
                "random_state": seed,
                "verbose": -1,
                "n_jobs": -1,
            }
            cls = LGBMClassifier
        elif model_name == "CatBoost":
            params = {
                "iterations": trial.suggest_int("iterations", 150, 350),
                "depth": trial.suggest_int("depth", 4, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 8.0),
                "auto_class_weights": "Balanced",
                "random_seed": seed,
                "verbose": 0,
            }
            cls = CatBoostClassifier
        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 120, 350),
                "max_depth": trial.suggest_int("max_depth", 6, 16),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
                "class_weight": "balanced_subsample",
                "random_state": seed,
                "n_jobs": -1,
            }
            cls = RandomForestClassifier

        scores = []
        for X_tr_f, y_tr_f, X_val_f, y_val_f in fold_arrays:
            m = cls(**params)
            m.fit(X_tr_f, y_tr_f)
            probs = m.predict_proba(X_val_f)[:, 1]
            preds = (probs >= 0.50).astype(int)
            met = compute_classification_metrics(y_val_f, preds, probs)
            scores.append(0.5 * met["f1_at_risk"] + 0.5 * met["auc_pr"])
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def run_advanced_training_pipeline(
    master_csv: str = "data/processed/master_student_features.csv",
    weekly_csv: str = "data/processed/weekly_student_sequences.csv",
    posts_csv: str = "data/synthetic/student_social_posts.csv",
    artifact_version: str = "v1.1.0",
    optuna_trials: int = 12,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes the complete Phase 3 leakage-free ML + DL training, Optuna optimization,
    calibration, threshold tuning, SHAP explainability, and versioned persistence pipeline.
    """
    logger.info("======================================================================")
    logger.info("   SOCIOACAD-NET PHASE 3 ADVANCED ML & DL TRAINING PIPELINE           ")
    logger.info("======================================================================")

    master_raw = pd.read_csv(master_csv)
    weekly_df = pd.read_csv(weekly_csv) if Path(weekly_csv).exists() else pd.DataFrame()
    posts_df = pd.read_csv(posts_csv) if Path(posts_csv).exists() else pd.DataFrame()

    clean_df, val_report = StudentFeaturePipeline.validate_dataframe(master_raw, require_target=True)
    enriched_df = engineer_multimodal_features(clean_df, weekly_df=weekly_df, posts_df=posts_df)

    y_all = enriched_df["is_at_risk"].astype(int).values
    student_ids = enriched_df["id_student"].values

    # Untouched 20% final holdout split BEFORE any preprocessing, SMOTE, or DL
    dev_idx, test_idx = train_test_split(
        np.arange(len(enriched_df)),
        test_size=0.20,
        random_state=seed,
        stratify=y_all,
    )
    X_dev_df = enriched_df.iloc[dev_idx].reset_index(drop=True)
    X_test_df = enriched_df.iloc[test_idx].reset_index(drop=True)
    y_dev = y_all[dev_idx]
    y_test = y_all[test_idx]

    n_pos_dev = int(np.sum(y_dev == 1))
    n_neg_dev = int(np.sum(y_dev == 0))
    pos_weight = float(n_neg_dev / max(1, n_pos_dev))
    dataset_version = compute_file_sha256(master_csv)
    registry = ExperimentRegistry()

    logger.info(f"Dev set: {len(X_dev_df)} | Untouched Holdout Test: {len(X_test_df)} | pos_weight={pos_weight:.2f}")

    # Build raw sequence tensors (unnormalized; normalization happens strictly per fold!)
    seq_len = 12
    X_seq_raw = np.zeros((len(enriched_df), seq_len, 6), dtype=np.float32)
    if not weekly_df.empty:
        from src.features.sequence_builder import FEATURE_COLS
        grouped = weekly_df.groupby("id_student")
        for i, sid in enumerate(student_ids):
            if sid in grouped.groups:
                s_data = grouped.get_group(sid).sort_values("week")
                for _, row in s_data.iterrows():
                    w = int(row["week"])
                    if 1 <= w <= seq_len:
                        X_seq_raw[i, w - 1, :] = row[FEATURE_COLS].values.astype(np.float32)
    X_seq_dev = X_seq_raw[dev_idx]
    X_seq_test = X_seq_raw[test_idx]

    # Fit full-dev preprocessing pipeline (only on dev set) for final holdout evaluation
    dev_pipe = StudentFeaturePipeline(use_scaler=True, winsorize=True)
    X_dev_arr = dev_pipe.fit_transform(X_dev_df)
    X_test_arr = dev_pipe.transform(X_test_df)
    feature_names = dev_pipe.feature_names_out_
    logger.info(f"Feature pipeline fitted on dev set: {len(feature_names)} features.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_dev_df, y_dev))

    # Precompute fold-local preprocessed arrays
    fold_data = []
    for tr_i, val_i in folds:
        f_pipe = StudentFeaturePipeline(use_scaler=True, winsorize=True)
        X_tr_f = f_pipe.fit_transform(X_dev_df.iloc[tr_i])
        X_val_f = f_pipe.transform(X_dev_df.iloc[val_i])
        fold_data.append((tr_i, val_i, X_tr_f, y_dev[tr_i], X_val_f, y_dev[val_i]))

    comparison_rows = []
    classification_reports = {}
    oof_store: Dict[str, np.ndarray] = {}
    test_prob_store: Dict[str, np.ndarray] = {}
    fitted_models: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Optuna Tuning for Top Tree/Boosting Models
    # ------------------------------------------------------------------
    logger.info(f"Running Optuna tuning ({optuna_trials} trials/model) on 5-fold CV...")
    tuned_params: Dict[str, Dict[str, Any]] = {}
    for m_name in ["XGBoost", "LightGBM", "CatBoost", "Random_Forest"]:
        bp, bv = _optuna_tune_model(m_name, X_dev_df, y_dev, pos_weight, n_trials=optuna_trials, n_splits=n_splits, seed=seed)
        tuned_params[m_name] = bp
        logger.info(f"Optuna best {m_name}: CV objective={bv:.4f}")

    # ------------------------------------------------------------------
    # 2. Evaluate All 10 ML Candidates
    # ------------------------------------------------------------------
    ml_candidates = _make_ml_candidates(pos_weight, seed=seed)
    ml_candidates["XGBoost_Tuned"] = XGBClassifier(
        **tuned_params["XGBoost"], scale_pos_weight=pos_weight, eval_metric="logloss", random_state=seed, n_jobs=-1
    )
    ml_candidates["LightGBM_Tuned"] = LGBMClassifier(
        **tuned_params["LightGBM"], class_weight="balanced", random_state=seed, verbose=-1, n_jobs=-1
    )
    ml_candidates["CatBoost_Tuned"] = CatBoostClassifier(
        **tuned_params["CatBoost"], auto_class_weights="Balanced", random_seed=seed, verbose=0
    )
    ml_candidates["Random_Forest_Tuned"] = RandomForestClassifier(
        **tuned_params["Random_Forest"], class_weight="balanced_subsample", random_state=seed, n_jobs=-1
    )

    for name, template in ml_candidates.items():
        t0 = time.time()
        oof_probs = np.zeros(len(y_dev), dtype=np.float32)
        fold_metrics_list = []

        for _, val_i, X_tr_f, y_tr_f, X_val_f, y_val_f in fold_data:
            clf = clone(template)
            if name == "Gradient_Boosting":
                sw = np.where(y_tr_f == 1, pos_weight, 1.0)
                clf.fit(X_tr_f, y_tr_f, sample_weight=sw)
            else:
                clf.fit(X_tr_f, y_tr_f)
            probs = clf.predict_proba(X_val_f)[:, 1]
            oof_probs[val_i] = probs
            preds = (probs >= 0.50).astype(int)
            fold_metrics_list.append(compute_classification_metrics(y_val_f, preds, probs))

        # Fit final model on full dev set & evaluate ONCE on untouched holdout test set
        final_clf = clone(template)
        if name == "Gradient_Boosting":
            sw_dev = np.where(y_dev == 1, pos_weight, 1.0)
            final_clf.fit(X_dev_arr, y_dev, sample_weight=sw_dev)
        else:
            final_clf.fit(X_dev_arr, y_dev)
        test_probs = final_clf.predict_proba(X_test_arr)[:, 1]
        test_preds = (test_probs >= 0.50).astype(int)
        holdout_met = compute_classification_metrics(y_test, test_preds, test_probs)
        elapsed = time.time() - t0

        cv_summary = {
            "accuracy_mean": float(np.mean([m["accuracy"] for m in fold_metrics_list])),
            "accuracy_std": float(np.std([m["accuracy"] for m in fold_metrics_list])),
            "f1_at_risk_mean": float(np.mean([m["f1_at_risk"] for m in fold_metrics_list])),
            "f1_at_risk_std": float(np.std([m["f1_at_risk"] for m in fold_metrics_list])),
            "auc_pr_mean": float(np.mean([m["auc_pr"] for m in fold_metrics_list])),
        }

        oof_store[name] = oof_probs
        test_prob_store[name] = test_probs
        fitted_models[name] = final_clf
        classification_reports[name] = holdout_met["classification_report"]

        comparison_rows.append({
            "Model": name,
            "Family": "ML",
            "CV_Accuracy": f"{cv_summary['accuracy_mean']:.4f} ± {cv_summary['accuracy_std']:.4f}",
            "CV_AtRisk_F1": f"{cv_summary['f1_at_risk_mean']:.4f} ± {cv_summary['f1_at_risk_std']:.4f}",
            "Accuracy": round(holdout_met["accuracy"], 4),
            "Balanced_Accuracy": round(holdout_met["balanced_accuracy"], 4),
            "Precision_AtRisk": round(holdout_met["precision_at_risk"], 4),
            "Recall_AtRisk": round(holdout_met["recall_at_risk"], 4),
            "F1_AtRisk": round(holdout_met["f1_at_risk"], 4),
            "Macro_F1": round(holdout_met["f1_macro"], 4),
            "Weighted_F1": round(holdout_met["f1_weighted"], 4),
            "ROC_AUC": round(holdout_met["auc_roc"], 4),
            "PR_AUC": round(holdout_met["auc_pr"], 4),
            "Confusion_Matrix": json.dumps(holdout_met["confusion_matrix"]),
        })
        registry.log_experiment(
            model_name=name,
            dataset_version=dataset_version,
            feature_config=f"multimodal_tabular_{len(feature_names)}f",
            hyperparameters=template.get_params() if hasattr(template, "get_params") else {},
            training_time_sec=elapsed,
            cv_metrics=cv_summary,
            holdout_metrics=holdout_met,
            artifact_version=artifact_version,
        )

    # ------------------------------------------------------------------
    # 3. SMOTE Comparison Inside Training Folds Only (on XGBoost_Tuned)
    # ------------------------------------------------------------------
    t0 = time.time()
    oof_smote = np.zeros(len(y_dev), dtype=np.float32)
    smote_folds = []
    for _, val_i, X_tr_f, y_tr_f, X_val_f, y_val_f in fold_data:
        sm = SMOTE(random_state=seed)
        X_res, y_res = sm.fit_resample(X_tr_f, y_tr_f)
        m_sm = XGBClassifier(**tuned_params["XGBoost"], scale_pos_weight=1.0, eval_metric="logloss", random_state=seed, n_jobs=-1)
        m_sm.fit(X_res, y_res)
        probs = m_sm.predict_proba(X_val_f)[:, 1]
        oof_smote[val_i] = probs
        smote_folds.append(compute_classification_metrics(y_val_f, (probs >= 0.50).astype(int), probs))

    sm_full = SMOTE(random_state=seed)
    X_dev_res, y_dev_res = sm_full.fit_resample(X_dev_arr, y_dev)
    m_sm_full = XGBClassifier(**tuned_params["XGBoost"], scale_pos_weight=1.0, eval_metric="logloss", random_state=seed, n_jobs=-1)
    m_sm_full.fit(X_dev_res, y_dev_res)
    test_sm = m_sm_full.predict_proba(X_test_arr)[:, 1]
    holdout_sm = compute_classification_metrics(y_test, (test_sm >= 0.50).astype(int), test_sm)
    cv_sm = {
        "accuracy_mean": float(np.mean([m["accuracy"] for m in smote_folds])),
        "accuracy_std": float(np.std([m["accuracy"] for m in smote_folds])),
        "f1_at_risk_mean": float(np.mean([m["f1_at_risk"] for m in smote_folds])),
        "f1_at_risk_std": float(np.std([m["f1_at_risk"] for m in smote_folds])),
        "auc_pr_mean": float(np.mean([m["auc_pr"] for m in smote_folds])),
    }
    comparison_rows.append({
        "Model": "XGBoost_Tuned_SMOTE",
        "Family": "ML+SMOTE",
        "CV_Accuracy": f"{cv_sm['accuracy_mean']:.4f} ± {cv_sm['accuracy_std']:.4f}",
        "CV_AtRisk_F1": f"{cv_sm['f1_at_risk_mean']:.4f} ± {cv_sm['f1_at_risk_std']:.4f}",
        "Accuracy": round(holdout_sm["accuracy"], 4),
        "Balanced_Accuracy": round(holdout_sm["balanced_accuracy"], 4),
        "Precision_AtRisk": round(holdout_sm["precision_at_risk"], 4),
        "Recall_AtRisk": round(holdout_sm["recall_at_risk"], 4),
        "F1_AtRisk": round(holdout_sm["f1_at_risk"], 4),
        "Macro_F1": round(holdout_sm["f1_macro"], 4),
        "Weighted_F1": round(holdout_sm["f1_weighted"], 4),
        "ROC_AUC": round(holdout_sm["auc_roc"], 4),
        "PR_AUC": round(holdout_sm["auc_pr"], 4),
        "Confusion_Matrix": json.dumps(holdout_sm["confusion_matrix"]),
    })
    classification_reports["XGBoost_Tuned_SMOTE"] = holdout_sm["classification_report"]

    # ------------------------------------------------------------------
    # 4. Deep Learning Models (Tabular MLP, TabNet, TEA-GRU v2, Attn-LSTM, Transformer)
    # ------------------------------------------------------------------
    import torch
    torch.set_num_threads(1)
    logger.info("Training DL_Tabular_MLP (5-fold CV)...")
    # 4a. Tabular MLP
    t0 = time.time()
    oof_mlp = np.zeros(len(y_dev), dtype=np.float32)
    mlp_folds = []
    test_mlp_preds = []
    for _, val_i, X_tr_f, y_tr_f, X_val_f, y_val_f in fold_data:
        vp, ep, _ = fit_predict_tabular_mlp(X_tr_f, y_tr_f, X_val_f, y_val_f, X_test_arr, seed=seed)
        oof_mlp[val_i] = vp
        test_mlp_preds.append(ep)
        mlp_folds.append(compute_classification_metrics(y_val_f, (vp >= 0.50).astype(int), vp))
    test_mlp = np.mean(test_mlp_preds, axis=0)
    hm_mlp = compute_classification_metrics(y_test, (test_mlp >= 0.50).astype(int), test_mlp)
    oof_store["DL_Tabular_MLP"] = oof_mlp
    test_prob_store["DL_Tabular_MLP"] = test_mlp
    classification_reports["DL_Tabular_MLP"] = hm_mlp["classification_report"]
    comparison_rows.append({
        "Model": "DL_Tabular_MLP",
        "Family": "DL-Tabular",
        "CV_Accuracy": f"{np.mean([m['accuracy'] for m in mlp_folds]):.4f} ± {np.std([m['accuracy'] for m in mlp_folds]):.4f}",
        "CV_AtRisk_F1": f"{np.mean([m['f1_at_risk'] for m in mlp_folds]):.4f} ± {np.std([m['f1_at_risk'] for m in mlp_folds]):.4f}",
        "Accuracy": round(hm_mlp["accuracy"], 4),
        "Balanced_Accuracy": round(hm_mlp["balanced_accuracy"], 4),
        "Precision_AtRisk": round(hm_mlp["precision_at_risk"], 4),
        "Recall_AtRisk": round(hm_mlp["recall_at_risk"], 4),
        "F1_AtRisk": round(hm_mlp["f1_at_risk"], 4),
        "Macro_F1": round(hm_mlp["f1_macro"], 4),
        "Weighted_F1": round(hm_mlp["f1_weighted"], 4),
        "ROC_AUC": round(hm_mlp["auc_roc"], 4),
        "PR_AUC": round(hm_mlp["auc_pr"], 4),
        "Confusion_Matrix": json.dumps(hm_mlp["confusion_matrix"]),
    })

    # 4b. TabNet
    logger.info("Training DL_TabNet (5-fold CV)...")
    oof_tabnet = np.zeros(len(y_dev), dtype=np.float32)
    tabnet_folds = []
    test_tabnet_preds = []
    for _, val_i, X_tr_f, y_tr_f, X_val_f, y_val_f in fold_data:
        tb = TabNetClassifier(n_d=8, n_a=8, n_steps=3, gamma=1.3, lambda_sparse=1e-3, seed=seed, verbose=0)
        tb.fit(
            X_tr_f, y_tr_f,
            eval_set=[(X_val_f, y_val_f)],
            eval_metric=["auc"],
            max_epochs=45,
            patience=8,
            batch_size=64,
            virtual_batch_size=32,
            weights=1,
        )
        vp = tb.predict_proba(X_val_f)[:, 1]
        oof_tabnet[val_i] = vp
        test_tabnet_preds.append(tb.predict_proba(X_test_arr)[:, 1])
        tabnet_folds.append(compute_classification_metrics(y_val_f, (vp >= 0.50).astype(int), vp))
    test_tabnet = np.mean(test_tabnet_preds, axis=0)
    hm_tb = compute_classification_metrics(y_test, (test_tabnet >= 0.50).astype(int), test_tabnet)
    oof_store["DL_TabNet"] = oof_tabnet
    test_prob_store["DL_TabNet"] = test_tabnet
    classification_reports["DL_TabNet"] = hm_tb["classification_report"]
    comparison_rows.append({
        "Model": "DL_TabNet",
        "Family": "DL-Tabular",
        "CV_Accuracy": f"{np.mean([m['accuracy'] for m in tabnet_folds]):.4f} ± {np.std([m['accuracy'] for m in tabnet_folds]):.4f}",
        "CV_AtRisk_F1": f"{np.mean([m['f1_at_risk'] for m in tabnet_folds]):.4f} ± {np.std([m['f1_at_risk'] for m in tabnet_folds]):.4f}",
        "Accuracy": round(hm_tb["accuracy"], 4),
        "Balanced_Accuracy": round(hm_tb["balanced_accuracy"], 4),
        "Precision_AtRisk": round(hm_tb["precision_at_risk"], 4),
        "Recall_AtRisk": round(hm_tb["recall_at_risk"], 4),
        "F1_AtRisk": round(hm_tb["f1_at_risk"], 4),
        "Macro_F1": round(hm_tb["f1_macro"], 4),
        "Weighted_F1": round(hm_tb["f1_weighted"], 4),
        "ROC_AUC": round(hm_tb["auc_roc"], 4),
        "PR_AUC": round(hm_tb["auc_pr"], 4),
        "Confusion_Matrix": json.dumps(hm_tb["confusion_matrix"]),
    })

    # 4c-e. Sequence Models on genuine 12-week trajectories
    for seq_key, seq_label in [
        ("tea_gru_v2", "DL_TEA_GRU_v2_Bidirectional"),
        ("attention_lstm", "DL_Attention_LSTM"),
        ("transformer", "DL_Temporal_Transformer"),
    ]:
        logger.info(f"Training {seq_label} (5-fold CV)...")
        oof_seq = np.zeros(len(y_dev), dtype=np.float32)
        seq_folds = []
        test_seq_preds = []
        for tr_i, val_i, _, y_tr_f, _, y_val_f in fold_data:
            vp, ep, _, _, _, _ = fit_predict_sequence_model(
                seq_key, X_seq_dev[tr_i], y_tr_f, X_seq_dev[val_i], y_val_f, X_seq_test, seed=seed
            )
            oof_seq[val_i] = vp
            test_seq_preds.append(ep)
            seq_folds.append(compute_classification_metrics(y_val_f, (vp >= 0.50).astype(int), vp))
        test_seq = np.mean(test_seq_preds, axis=0)
        hm_seq = compute_classification_metrics(y_test, (test_seq >= 0.50).astype(int), test_seq)
        oof_store[seq_label] = oof_seq
        test_prob_store[seq_label] = test_seq
        classification_reports[seq_label] = hm_seq["classification_report"]
        comparison_rows.append({
            "Model": seq_label,
            "Family": "DL-Sequence",
            "CV_Accuracy": f"{np.mean([m['accuracy'] for m in seq_folds]):.4f} ± {np.std([m['accuracy'] for m in seq_folds]):.4f}",
            "CV_AtRisk_F1": f"{np.mean([m['f1_at_risk'] for m in seq_folds]):.4f} ± {np.std([m['f1_at_risk'] for m in seq_folds]):.4f}",
            "Accuracy": round(hm_seq["accuracy"], 4),
            "Balanced_Accuracy": round(hm_seq["balanced_accuracy"], 4),
            "Precision_AtRisk": round(hm_seq["precision_at_risk"], 4),
            "Recall_AtRisk": round(hm_seq["recall_at_risk"], 4),
            "F1_AtRisk": round(hm_seq["f1_at_risk"], 4),
            "Macro_F1": round(hm_seq["f1_macro"], 4),
            "Weighted_F1": round(hm_seq["f1_weighted"], 4),
            "ROC_AUC": round(hm_seq["auc_roc"], 4),
            "PR_AUC": round(hm_seq["auc_pr"], 4),
            "Confusion_Matrix": json.dumps(hm_seq["confusion_matrix"]),
        })

    # ------------------------------------------------------------------
    # 5. Ensembles (Soft Voting, Stacking, Calibrated + Threshold-Tuned)
    # ------------------------------------------------------------------
    ensemble_members = ["CatBoost_Tuned", "LightGBM_Tuned", "XGBoost_Tuned", "Random_Forest_Tuned", "DL_TEA_GRU_v2_Bidirectional"]
    oof_matrix = np.column_stack([oof_store[m] for m in ensemble_members])
    test_matrix = np.column_stack([test_prob_store[m] for m in ensemble_members])

    # 5a. Soft Voting
    oof_vote = np.mean(oof_matrix, axis=1)
    test_vote = np.mean(test_matrix, axis=1)
    hm_vote = compute_classification_metrics(y_test, (test_vote >= 0.50).astype(int), test_vote)
    classification_reports["Ensemble_Soft_Voting"] = hm_vote["classification_report"]
    comparison_rows.append({
        "Model": "Ensemble_Soft_Voting",
        "Family": "Ensemble",
        "CV_Accuracy": "OOF-Aggregated",
        "CV_AtRisk_F1": f"{compute_classification_metrics(y_dev, (oof_vote >= 0.50).astype(int), oof_vote)['f1_at_risk']:.4f}",
        "Accuracy": round(hm_vote["accuracy"], 4),
        "Balanced_Accuracy": round(hm_vote["balanced_accuracy"], 4),
        "Precision_AtRisk": round(hm_vote["precision_at_risk"], 4),
        "Recall_AtRisk": round(hm_vote["recall_at_risk"], 4),
        "F1_AtRisk": round(hm_vote["f1_at_risk"], 4),
        "Macro_F1": round(hm_vote["f1_macro"], 4),
        "Weighted_F1": round(hm_vote["f1_weighted"], 4),
        "ROC_AUC": round(hm_vote["auc_roc"], 4),
        "PR_AUC": round(hm_vote["auc_pr"], 4),
        "Confusion_Matrix": json.dumps(hm_vote["confusion_matrix"]),
    })

    # 5b. Stacking + Platt Calibration + Threshold Optimization
    stack_meta = LogisticRegression(C=1.0, class_weight="balanced", random_state=seed)
    stack_meta.fit(oof_matrix, y_dev)
    oof_stack = stack_meta.predict_proba(oof_matrix)[:, 1]
    test_stack = stack_meta.predict_proba(test_matrix)[:, 1]

    calibrator = LogisticRegression(C=1.0, random_state=seed)
    calibrator.fit(oof_stack.reshape(-1, 1), y_dev)
    oof_cal = calibrator.predict_proba(oof_stack.reshape(-1, 1))[:, 1]
    test_cal = calibrator.predict_proba(test_stack.reshape(-1, 1))[:, 1]

    opt_tau, opt_oof_f1 = optimize_threshold(y_dev, oof_cal, min_recall=0.75)
    logger.info(f"Optimal OOF calibrated threshold tau* = {opt_tau:.2f} (OOF At-Risk F1 = {opt_oof_f1:.4f})")

    hm_stack = compute_classification_metrics(y_test, (test_cal >= opt_tau).astype(int), test_cal)
    classification_reports["Ensemble_Calibrated_Stacking"] = hm_stack["classification_report"]
    comparison_rows.append({
        "Model": "Ensemble_Calibrated_Stacking",
        "Family": "Ensemble",
        "CV_Accuracy": "OOF-Calibrated",
        "CV_AtRisk_F1": f"{opt_oof_f1:.4f} (@tau={opt_tau:.2f})",
        "Accuracy": round(hm_stack["accuracy"], 4),
        "Balanced_Accuracy": round(hm_stack["balanced_accuracy"], 4),
        "Precision_AtRisk": round(hm_stack["precision_at_risk"], 4),
        "Recall_AtRisk": round(hm_stack["recall_at_risk"], 4),
        "F1_AtRisk": round(hm_stack["f1_at_risk"], 4),
        "Macro_F1": round(hm_stack["f1_macro"], 4),
        "Weighted_F1": round(hm_stack["f1_weighted"], 4),
        "ROC_AUC": round(hm_stack["auc_roc"], 4),
        "PR_AUC": round(hm_stack["auc_pr"], 4),
        "Confusion_Matrix": json.dumps(hm_stack["confusion_matrix"]),
    })

    # ------------------------------------------------------------------
    # 6. Save Evaluation Reports & Production Bundle
    # ------------------------------------------------------------------
    comp_df = pd.DataFrame(comparison_rows).sort_values("F1_AtRisk", ascending=False).reset_index(drop=True)
    Path("reports/metrics").mkdir(parents=True, exist_ok=True)
    comp_df.to_csv("reports/metrics/model_comparison.csv", index=False)
    with open("reports/metrics/classification_reports.json", "w", encoding="utf-8") as f:
        json.dump(classification_reports, f, indent=2)

    # Select best single deployable tabular model for SHAP & bundle (calibrated + threshold tuned)
    best_tab_name = max(
        ["CatBoost_Tuned", "LightGBM_Tuned", "XGBoost_Tuned", "Random_Forest_Tuned"],
        key=lambda k: compute_classification_metrics(y_dev, (oof_store[k] >= 0.50).astype(int), oof_store[k])["f1_at_risk"],
    )
    best_tab_model = fitted_models[best_tab_name]
    tab_calibrator = LogisticRegression(C=1.0, random_state=seed)
    tab_calibrator.fit(oof_store[best_tab_name].reshape(-1, 1), y_dev)
    oof_tab_cal = tab_calibrator.predict_proba(oof_store[best_tab_name].reshape(-1, 1))[:, 1]
    tab_tau, _ = optimize_threshold(y_dev, oof_tab_cal, min_recall=0.75)

    # Global SHAP importance
    shap_exp = SocioAcadSHAPExplainer(model=best_tab_model, feature_names=feature_names)
    shap_exp.fit(X_dev_arr[:100])
    global_imp_df = shap_exp.get_global_importance(X_test_arr, top_k=20)
    global_imp_df.to_csv("reports/metrics/shap_global_importance.csv", index=False)
    shap_exp.save_global_summary_plot(X_test_arr, out_path="reports/figures/shap_global_importance.png", top_k=15)

    bundle_dir = save_production_bundle(
        version=artifact_version,
        pipeline=dev_pipe,
        model=best_tab_model,
        calibrator=tab_calibrator,
        threshold=tab_tau,
        shap_background=X_dev_arr[:100],
        metadata={
            "best_deployable_model": best_tab_name,
            "dataset_version": dataset_version,
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "optimal_threshold": tab_tau,
            "validation_report": val_report,
            "holdout_metrics": compute_classification_metrics(
                y_test,
                (tab_calibrator.predict_proba(test_prob_store[best_tab_name].reshape(-1, 1))[:, 1] >= tab_tau).astype(int),
                tab_calibrator.predict_proba(test_prob_store[best_tab_name].reshape(-1, 1))[:, 1],
            ),
        },
    )
    logger.info(f"Saved production bundle ({best_tab_name} @ tau={tab_tau}) to {bundle_dir}")

    return {
        "comparison_df": comp_df,
        "best_deployable_model": best_tab_name,
        "bundle_dir": str(bundle_dir),
    }


if __name__ == "__main__":
    run_advanced_training_pipeline()
