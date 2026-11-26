import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LEAKAGE_COLUMNS = {
    "latent_risk",
    "socioacad_risk_prob",
    "final_result",
    "is_at_risk",
    "id_student",
    "cluster_id",
    "persona",
}

CONSTANT_OR_REDUNDANT_COLUMNS = {
    "assessments_taken",       # constant 3.0 in dataset
    "sentiment_volatility",    # exact duplicate of sentiment_std
    "avg_weekly_clicks",       # exact linear multiple of total_vle_clicks / 12
    "peer_connection_count",   # exact linear multiple of degree_centrality * (N - 1)
}

CATEGORICAL_FEATURES = [
    "code_module",
    "code_presentation",
    "gender",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
]

NUMERIC_BASE_FEATURES = [
    "num_of_prev_attempts",
    "studied_credits",
    "mean_assessment_score",
    "min_assessment_score",
    "avg_submission_date",
    "total_vle_clicks",
    "vle_click_std",
    "total_late_night_clicks",
    "vle_late_night_fraction",
    "mean_sentiment",
    "sentiment_std",
    "negative_post_ratio",
    "positive_post_ratio",
    "posting_frequency",
    "late_night_ratio",
    "avg_response_latency_hrs",
    "engagement_diversity",
    "degree_centrality",
    "betweenness_centrality",
    "pagerank",
    "clustering_coefficient",
    "spsvi_score",
]

ENGINEERED_NUMERIC_FEATURES = [
    "score_trend_slope",
    "score_drop_w4_to_w12",
    "score_volatility",
    "early_assessment_score",
    "vle_decay_ratio",
    "vle_clicks_slope",
    "vle_zero_activity_weeks",
    "vle_cv",
    "sentiment_trend_slope",
    "late_term_spsvi_delta",
    "neg_to_pos_post_ratio",
    "clicks_per_credit",
]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips numeric features to training-fold [lower_q, upper_q] quantiles."""

    def __init__(self, lower_quantile: float = 0.005, upper_quantile: float = 0.995):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.lower_bounds_ = None
        self.upper_bounds_ = None

    def fit(self, X: np.ndarray, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(X_arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(X_arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None


class StudentFeaturePipeline:
    """
    Reusable, leakage-free preprocessing pipeline for SocioAcad-Net.
    - Validates schema, types, duplicates, and leakage columns.
    - Fits imputation, outlier winsorization, numeric scaling, categorical one-hot encoding,
      and variance-based feature selection strictly on training data.
    """

    def __init__(
        self,
        numeric_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        use_scaler: bool = True,
        winsorize: bool = True,
    ):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features or list(CATEGORICAL_FEATURES)
        self.use_scaler = use_scaler
        self.winsorize = winsorize

        self.active_numeric_cols_: List[str] = []
        self.active_categorical_cols_: List[str] = []
        self.column_transformer_: Optional[ColumnTransformer] = None
        self.variance_selector_: Optional[VarianceThreshold] = None
        self.feature_names_out_: List[str] = []
        self.outlier_summary_: Dict[str, int] = {}
        self.is_fitted_: bool = False

    @staticmethod
    def validate_dataframe(
        df: pd.DataFrame,
        require_target: bool = False,
        drop_duplicates: bool = True,
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Validates input DataFrame schema, types, missing values, and duplicates.
        Returns (cleaned_df, validation_report).
        """
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("Input DataFrame must be a non-empty pandas DataFrame.")

        cleaned = df.copy()
        report = {
            "initial_rows": int(len(cleaned)),
            "initial_cols": int(len(cleaned.columns)),
            "duplicate_rows_removed": 0,
            "duplicate_ids_removed": 0,
            "missing_values_total": int(cleaned.isnull().sum().sum()),
            "leakage_cols_stripped": [],
        }

        if drop_duplicates:
            before = len(cleaned)
            cleaned = cleaned.drop_duplicates()
            report["duplicate_rows_removed"] = int(before - len(cleaned))
            if "id_student" in cleaned.columns:
                before_id = len(cleaned)
                cleaned = cleaned.drop_duplicates(subset=["id_student"], keep="first")
                report["duplicate_ids_removed"] = int(before_id - len(cleaned))

        if require_target and "is_at_risk" not in cleaned.columns:
            raise ValueError("Target column 'is_at_risk' is required for training/evaluation.")

        return cleaned.reset_index(drop=True), report

    @staticmethod
    def strip_leakage_and_redundant(df: pd.DataFrame) -> pd.DataFrame:
        """Removes all leakage, target, and redundant columns before feature transformation."""
        drop_cols = [
            c for c in df.columns
            if c in LEAKAGE_COLUMNS or c in CONSTANT_OR_REDUNDANT_COLUMNS
        ]
        return df.drop(columns=drop_cols, errors="ignore")

    def _resolve_columns(self, df: pd.DataFrame):
        candidate_num = self.numeric_features or (NUMERIC_BASE_FEATURES + ENGINEERED_NUMERIC_FEATURES)
        self.active_numeric_cols_ = [
            c for c in candidate_num
            if c in df.columns and c not in LEAKAGE_COLUMNS and c not in CONSTANT_OR_REDUNDANT_COLUMNS
        ]
        self.active_categorical_cols_ = [
            c for c in self.categorical_features
            if c in df.columns and c not in LEAKAGE_COLUMNS and c not in CONSTANT_OR_REDUNDANT_COLUMNS
        ]
        if not self.active_numeric_cols_ and not self.active_categorical_cols_:
            raise ValueError("No valid numeric or categorical feature columns found in input DataFrame.")

    def _compute_outlier_summary(self, df: pd.DataFrame):
        summary = {}
        for col in self.active_numeric_cols_:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(series) < 4:
                summary[col] = 0
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                summary[col] = 0
                continue
            outliers = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
            summary[col] = outliers
        self.outlier_summary_ = summary

    def fit(self, X_df: pd.DataFrame, y=None):
        """Fits all preprocessing steps exclusively on training DataFrame."""
        clean_df, _ = self.validate_dataframe(X_df, require_target=False, drop_duplicates=False)
        safe_df = self.strip_leakage_and_redundant(clean_df)
        self._resolve_columns(safe_df)
        self._compute_outlier_summary(safe_df)

        num_steps = [("imputer", SimpleImputer(strategy="median"))]
        if self.winsorize:
            num_steps.append(("winsorizer", Winsorizer(0.005, 0.995)))
        if self.use_scaler:
            num_steps.append(("scaler", StandardScaler()))

        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]

        transformers = []
        if self.active_numeric_cols_:
            transformers.append(("num", Pipeline(num_steps), self.active_numeric_cols_))
        if self.active_categorical_cols_:
            transformers.append(("cat", Pipeline(cat_steps), self.active_categorical_cols_))

        self.column_transformer_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )

        X_trans = self.column_transformer_.fit_transform(safe_df)
        raw_names = list(self.column_transformer_.get_feature_names_out())

        self.variance_selector_ = VarianceThreshold(threshold=1e-8)
        self.variance_selector_.fit(X_trans)
        support = self.variance_selector_.get_support()
        self.feature_names_out_ = [name for name, keep in zip(raw_names, support) if keep]
        self.is_fitted_ = True
        return self

    def transform(self, X_df: pd.DataFrame) -> np.ndarray:
        """Transforms any DataFrame using parameters fitted on training data only."""
        if not self.is_fitted_:
            raise RuntimeError("StudentFeaturePipeline must be fitted before calling transform().")

        df_copy = X_df.copy()
        for col in self.active_numeric_cols_:
            if col not in df_copy.columns:
                df_copy[col] = np.nan
            else:
                df_copy[col] = pd.to_numeric(df_copy[col], errors="coerce")
        for col in self.active_categorical_cols_:
            if col not in df_copy.columns:
                df_copy[col] = np.nan
            else:
                df_copy[col] = df_copy[col].astype(object)

        X_trans = self.column_transformer_.transform(df_copy)
        return self.variance_selector_.transform(X_trans).astype(np.float32)

    def fit_transform(self, X_df: pd.DataFrame, y=None) -> np.ndarray:
        return self.fit(X_df, y).transform(X_df)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "StudentFeaturePipeline":
        return joblib.load(path)
