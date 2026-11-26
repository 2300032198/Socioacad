"""Demographic-Free Tier-1 Academic+VLE Feature Pipeline (Phase 7.5.4 Stage S3).

Implements:
- Separate Tier-1 feature engineering across T28, T56, and T84 horizons.
- 10 deterministic row-local derived features with denominator-zero guards.
- Train-only preprocessing via SimpleImputer + StandardScaler + OneHotEncoder(handle_unknown="ignore").
- Hard blocklist enforcement against protected demographics, target/audit, and synthetic social columns.
- Track A (StratifiedGroupKFold by id_student) and Track B (chronological 2013->2014 + student-disjoint) splitters.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_DATA_DIR = Path("data/processed/oulad_canonical")
CUTOFF_HORIZONS: Tuple[int, ...] = (28, 56, 84)
KEY_COLUMNS: Tuple[str, ...] = ("code_module", "code_presentation", "id_student")

BASE_NUMERIC_FEATURES: Tuple[str, ...] = (
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "module_presentation_length",
    "assessments_submitted_count",
    "mean_assessment_score",
    "min_assessment_score",
    "max_assessment_score",
    "avg_submission_delay",
    "late_submission_ratio",
    "banked_assessment_count",
    "weighted_assessment_score",
    "has_submitted_assessment",
    "total_vle_clicks",
    "pre_start_clicks",
    "recent_14d_clicks",
    "recent_7d_clicks",
    "vle_interaction_records",
    "avg_clicks_per_record",
    "vle_click_std",
    "active_vle_days",
    "unique_vle_sites",
    "avg_clicks_per_active_day",
    "clicks_oucontent",
    "clicks_forumng",
    "clicks_quiz",
    "clicks_resource",
    "clicks_subpage",
    "clicks_homepage",
    "clicks_url",
    "clicks_ouwiki",
    "has_vle_activity",
)

DERIVED_TIER1_FEATURES: Tuple[str, ...] = (
    "log_total_vle_clicks",
    "recent_14d_click_share",
    "recent_7d_click_share",
    "vle_consistency_rate",
    "score_range",
    "clicks_per_credit",
    "academic_vle_engagement_index",
    "forum_to_content_ratio",
    "quiz_to_total_ratio",
    "is_october_intake",
)

NUMERIC_FEATURES: Tuple[str, ...] = BASE_NUMERIC_FEATURES + DERIVED_TIER1_FEATURES
CATEGORICAL_FEATURES: Tuple[str, ...] = ("code_module",)

EXCLUDED_BLOCKLIST: Tuple[str, ...] = (
    # Protected demographics (OD-04)
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    # Target & audit columns (OD-03)
    "final_result",
    "is_at_risk",
    "date_unregistration",
    "id_student",
    # Raw presentation year (temporal leakage prevention)
    "code_presentation",
    # Legacy synthetic social / risk features
    "latent_risk",
    "socioacad_risk_prob",
    "spsvi_score",
    "mean_sentiment",
    "degree_centrality",
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def engineer_tier1_features(df: pd.DataFrame, t_cut: int) -> pd.DataFrame:
    """Compute all 10 deterministic row-local Tier-1 Academic+VLE features for horizon t_cut."""
    if t_cut not in CUTOFF_HORIZONS:
        raise ValueError(f"Unsupported cutoff horizon t_cut={t_cut}; expected one of {CUTOFF_HORIZONS}")

    protected_leaks = {"gender", "region", "highest_education", "imd_band", "age_band", "disability"}.intersection(
        df.columns
    )
    if protected_leaks:
        raise AssertionError(f"Protected demographic columns present in input dataframe: {protected_leaks}")

    out = df.copy()
    total_clicks = np.maximum(out["total_vle_clicks"].astype("float64"), 0.0)
    credits = np.maximum(out["studied_credits"].astype("float64"), 1.0)

    out["log_total_vle_clicks"] = np.log1p(total_clicks)
    out["recent_14d_click_share"] = out["recent_14d_clicks"].astype("float64") / (total_clicks + 1.0)
    out["recent_7d_click_share"] = out["recent_7d_clicks"].astype("float64") / (total_clicks + 1.0)
    out["vle_consistency_rate"] = out["active_vle_days"].astype("float64") / float(t_cut)
    out["score_range"] = out["max_assessment_score"].astype("float64") - out["min_assessment_score"].astype("float64")
    out["clicks_per_credit"] = total_clicks / credits
    out["academic_vle_engagement_index"] = out["weighted_assessment_score"].astype("float64") * np.log1p(total_clicks)
    out["forum_to_content_ratio"] = out["clicks_forumng"].astype("float64") / (
        np.maximum(out["clicks_oucontent"].astype("float64"), 0.0) + 1.0
    )
    out["quiz_to_total_ratio"] = out["clicks_quiz"].astype("float64") / (total_clicks + 1.0)
    out["is_october_intake"] = out["code_presentation"].astype(str).str.endswith("J").astype("int64")

    return out.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)


class OuladTier1FeaturePipeline:
    """Train-only preprocessing pipeline for demographic-free Tier-1 OULAD features."""

    def __init__(self, t_cut: int = 56) -> None:
        if t_cut not in CUTOFF_HORIZONS:
            raise ValueError(f"Unsupported cutoff horizon t_cut={t_cut}; expected one of {CUTOFF_HORIZONS}")
        self.t_cut = t_cut
        self.numeric_features: List[str] = list(NUMERIC_FEATURES)
        self.categorical_features: List[str] = list(CATEGORICAL_FEATURES)
        self.preprocessor_: ColumnTransformer | None = None
        self.feature_names_out_: List[str] = []

    def _prepare_engineered(self, df: pd.DataFrame) -> pd.DataFrame:
        if all(col in df.columns for col in DERIVED_TIER1_FEATURES):
            return df
        return engineer_tier1_features(df, t_cut=self.t_cut)

    def _assert_no_blocked_features(self, feature_names: List[str]) -> None:
        for fname in feature_names:
            for blocked in EXCLUDED_BLOCKLIST:
                if blocked == "code_module":
                    continue
                if fname == blocked or fname.endswith(f"__{blocked}") or f"__{blocked}_" in fname:
                    raise AssertionError(f"Blocked feature '{blocked}' leaked into output feature '{fname}'")

    def fit(self, train_df: pd.DataFrame, y: pd.Series | None = None) -> "OuladTier1FeaturePipeline":
        """Fit imputer, scaler, and one-hot encoder strictly on training data."""
        eng = self._prepare_engineered(train_df)

        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        self.preprocessor_ = ColumnTransformer(
            transformers=[
                ("num", num_pipe, self.numeric_features),
                ("cat", cat_pipe, self.categorical_features),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        self.preprocessor_.fit(eng[self.numeric_features + self.categorical_features])
        self.feature_names_out_ = list(self.preprocessor_.get_feature_names_out())
        self._assert_no_blocked_features(self.feature_names_out_)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform data using parameters fitted strictly on training data."""
        if self.preprocessor_ is None:
            raise RuntimeError("OuladTier1FeaturePipeline must be fitted before calling transform().")
        eng = self._prepare_engineered(df)
        X = self.preprocessor_.transform(eng[self.numeric_features + self.categorical_features])
        X_arr = np.asarray(X, dtype=np.float64)
        if not np.isfinite(X_arr).all():
            raise ValueError("Non-finite values (NaN/Inf) detected in transformed Tier-1 feature matrix.")
        return X_arr

    def fit_transform(self, train_df: pd.DataFrame, y: pd.Series | None = None) -> np.ndarray:
        """Fit on train_df and return transformed array."""
        return self.fit(train_df, y=y).transform(train_df)


def split_track_a_grouped(
    df: pd.DataFrame,
    n_splits: int = 5,
    test_fold: int = 0,
) -> Dict[str, pd.DataFrame]:
    """Create Track A student-grouped outer 80/20 split with zero id_student overlap."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(sgkf.split(df, df["is_at_risk"], groups=df["id_student"]))
    train_idx, test_idx = folds[test_fold]
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df["id_student"]).intersection(set(test_df["id_student"]))
    if overlap:
        raise AssertionError(f"Track A student overlap detected: {len(overlap)} students")

    return {"train": train_df, "test": test_df}


def get_track_a_inner_folds(
    train_df: pd.DataFrame,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return Track A inner 5-fold StratifiedGroupKFold indices with zero student overlap checks."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, val_idx in sgkf.split(train_df, train_df["is_at_risk"], groups=train_df["id_student"]):
        s_tr = set(train_df.iloc[tr_idx]["id_student"])
        s_va = set(train_df.iloc[val_idx]["id_student"])
        if s_tr.intersection(s_va):
            raise AssertionError("Inner Track A fold student overlap detected.")
        folds.append((tr_idx, val_idx))
    return folds


def split_track_b_chronological(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Create Track B chronological presentation splits (2013B+2013J -> 2014B -> 2014J) + disjoint subsets."""
    train_df = df.loc[df["code_presentation"].isin(["2013B", "2013J"])].reset_index(drop=True)
    val_full = df.loc[df["code_presentation"] == "2014B"].reset_index(drop=True)
    test_full = df.loc[df["code_presentation"] == "2014J"].reset_index(drop=True)

    seen_train = set(train_df["id_student"])
    val_disjoint = val_full.loc[~val_full["id_student"].isin(seen_train)].reset_index(drop=True)

    seen_train_val = seen_train | set(val_full["id_student"])
    test_disjoint = test_full.loc[~test_full["id_student"].isin(seen_train_val)].reset_index(drop=True)

    if seen_train.intersection(set(val_disjoint["id_student"])):
        raise AssertionError("Student overlap in val_disjoint")
    if seen_train_val.intersection(set(test_disjoint["id_student"])):
        raise AssertionError("Student overlap in test_disjoint")

    return {
        "train": train_df,
        "val_full": val_full,
        "val_disjoint": val_disjoint,
        "test_full": test_full,
        "test_disjoint": test_disjoint,
    }


def _split_summary(df: pd.DataFrame) -> Dict[str, object]:
    return {
        "rows": int(len(df)),
        "unique_students": int(df["id_student"].nunique()),
        "at_risk_count": int(df["is_at_risk"].sum()),
        "at_risk_rate": round(float(df["is_at_risk"].mean()), 6) if len(df) > 0 else 0.0,
    }


def build_tier1_feature_artifacts(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, object]:
    """Generate Tier-1 feature Parquets and manifest across T28, T56, and T84 without modifying S2 inputs."""
    input_checksums: Dict[str, str] = {}
    output_checksums: Dict[str, str] = {}
    horizons_summary: Dict[str, object] = {}

    for t_cut in CUTOFF_HORIZONS:
        in_path = data_dir / f"cohort_t{t_cut}.parquet"
        if not in_path.exists():
            raise FileNotFoundError(f"Missing S2 canonical cohort file: {in_path}")
        input_checksums[in_path.name] = compute_sha256(in_path)

        cohort_df = pd.read_parquet(in_path)
        tier1_df = engineer_tier1_features(cohort_df, t_cut=t_cut)

        out_path = data_dir / f"tier1_features_t{t_cut}.parquet"
        tier1_df.to_parquet(out_path, index=False, compression="snappy")
        output_checksums[out_path.name] = compute_sha256(out_path)

        track_a = split_track_a_grouped(tier1_df)
        track_b = split_track_b_chronological(tier1_df)

        # Verify train-only fit on Track B handles unseen CCC in 2014B/2014J
        pipe_b = OuladTier1FeaturePipeline(t_cut=t_cut)
        X_tr_b = pipe_b.fit_transform(track_b["train"])
        X_va_b = pipe_b.transform(track_b["val_full"])
        X_te_b = pipe_b.transform(track_b["test_full"])

        # Verify train-only fit on Track A
        pipe_a = OuladTier1FeaturePipeline(t_cut=t_cut)
        X_tr_a = pipe_a.fit_transform(track_a["train"])
        X_te_a = pipe_a.transform(track_a["test"])

        horizons_summary[f"T{t_cut}"] = {
            "cutoff_day": t_cut,
            "rows": int(len(tier1_df)),
            "parquet_columns": int(tier1_df.shape[1]),
            "track_a": {
                "train": _split_summary(track_a["train"]),
                "test": _split_summary(track_a["test"]),
                "transformed_feature_dim": int(X_tr_a.shape[1]),
                "test_transformed_shape": list(X_te_a.shape),
            },
            "track_b_chronological": {
                "train": _split_summary(track_b["train"]),
                "val_full": _split_summary(track_b["val_full"]),
                "val_disjoint": _split_summary(track_b["val_disjoint"]),
                "test_full": _split_summary(track_b["test_full"]),
                "test_disjoint": _split_summary(track_b["test_disjoint"]),
                "transformed_feature_dim": int(X_tr_b.shape[1]),
                "val_transformed_shape": list(X_va_b.shape),
                "test_transformed_shape": list(X_te_b.shape),
                "feature_names_out": pipe_b.feature_names_out_,
            },
        }

    manifest = {
        "schema_version": "1.0.0",
        "phase": "7.5.4-S3",
        "cutoffs": list(CUTOFF_HORIZONS),
        "base_numeric_feature_count": len(BASE_NUMERIC_FEATURES),
        "derived_feature_count": len(DERIVED_TIER1_FEATURES),
        "total_numeric_feature_count": len(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "excluded_blocklist": list(EXCLUDED_BLOCKLIST),
        "input_checksums_sha256": input_checksums,
        "output_checksums_sha256": output_checksums,
        "horizons": horizons_summary,
    }

    manifest_path = data_dir / "tier1_feature_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    res = build_tier1_feature_artifacts()
    print(json.dumps({
        "phase": res["phase"],
        "base_numeric_feature_count": res["base_numeric_feature_count"],
        "derived_feature_count": res["derived_feature_count"],
        "total_numeric_feature_count": res["total_numeric_feature_count"],
        "horizons": {
            k: {
                "rows": v["rows"],
                "track_a_dim": v["track_a"]["transformed_feature_dim"],
                "track_b_dim": v["track_b_chronological"]["transformed_feature_dim"],
                "val_disjoint_rows": v["track_b_chronological"]["val_disjoint"]["rows"],
                "test_disjoint_rows": v["track_b_chronological"]["test_disjoint"]["rows"],
            }
            for k, v in res["horizons"].items()
        },
    }, indent=2))
