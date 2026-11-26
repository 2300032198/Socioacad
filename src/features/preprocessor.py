import pandas as pd
import numpy as np
from typing import Optional


def _compute_linear_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Computes ordinary least-squares slope for short 1D trajectories."""
    if len(x) < 2 or np.std(x) == 0:
        return 0.0
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    denom = np.sum((x - x_mean) ** 2)
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)


def extract_academic_features(
    student_info: pd.DataFrame,
    student_assessment: pd.DataFrame,
    student_vle: pd.DataFrame,
) -> pd.DataFrame:
    """
    Computes summary academic and VLE-clickstream metrics:
    - mean_assessment_score, min_assessment_score, assessments_taken, avg_submission_date
    - score_trend_slope, score_drop_w4_to_w12, score_volatility, early_assessment_score
    - total_vle_clicks, avg_weekly_clicks, vle_click_std, vle_late_night_fraction
    - vle_decay_ratio, vle_clicks_slope, vle_zero_activity_weeks, vle_cv
    """
    # 1. Assessment metrics
    assess_sorted = student_assessment.sort_values(["id_student", "assessment_week"])
    assess_summary = assess_sorted.groupby("id_student").agg(
        mean_assessment_score=("score", "mean"),
        min_assessment_score=("score", "min"),
        assessments_taken=("score", "count"),
        avg_submission_date=("date_submitted", "mean"),
        score_volatility=("score", "std"),
        early_assessment_score=("score", "first"),
        last_assessment_score=("score", "last"),
    ).reset_index()

    assess_summary["score_volatility"] = assess_summary["score_volatility"].fillna(0.0)
    assess_summary["score_drop_w4_to_w12"] = (
        assess_summary["last_assessment_score"] - assess_summary["early_assessment_score"]
    )
    assess_summary = assess_summary.drop(columns=["last_assessment_score"])

    slopes = {}
    for sid, grp in assess_sorted.groupby("id_student"):
        slopes[sid] = _compute_linear_slope(
            grp["assessment_week"].values.astype(float),
            grp["score"].values.astype(float),
        )
    assess_summary["score_trend_slope"] = assess_summary["id_student"].map(slopes).fillna(0.0)

    # 2. VLE Clickstream metrics
    vle_sorted = student_vle.sort_values(["id_student", "week"])
    vle_summary = vle_sorted.groupby("id_student").agg(
        total_vle_clicks=("sum_click", "sum"),
        avg_weekly_clicks=("sum_click", "mean"),
        vle_click_std=("sum_click", "std"),
        total_late_night_clicks=("late_night_clicks", "sum"),
        vle_zero_activity_weeks=("sum_click", lambda s: int((s < 10).sum())),
    ).reset_index()

    vle_summary["vle_late_night_fraction"] = (
        vle_summary["total_late_night_clicks"] / (vle_summary["total_vle_clicks"] + 1e-5)
    ).clip(0.0, 1.0)
    vle_summary["vle_cv"] = (
        vle_summary["vle_click_std"].fillna(0.0) / (vle_summary["avg_weekly_clicks"].fillna(0.0) + 1e-5)
    )

    vle_slopes = {}
    vle_decay = {}
    for sid, grp in vle_sorted.groupby("id_student"):
        weeks = grp["week"].values.astype(float)
        clicks = grp["sum_click"].values.astype(float)
        vle_slopes[sid] = _compute_linear_slope(weeks, clicks)
        early = clicks[weeks <= 4]
        late = clicks[weeks >= 9]
        early_mean = float(np.mean(early)) if len(early) > 0 else 0.0
        late_mean = float(np.mean(late)) if len(late) > 0 else 0.0
        vle_decay[sid] = float(late_mean / (early_mean + 1e-5))

    vle_summary["vle_clicks_slope"] = vle_summary["id_student"].map(vle_slopes).fillna(0.0)
    vle_summary["vle_decay_ratio"] = vle_summary["id_student"].map(vle_decay).fillna(1.0)

    # 3. Merge with demographic / course info
    base = student_info.copy()
    base = base.merge(assess_summary, on="id_student", how="left")
    base = base.merge(vle_summary, on="id_student", how="left")

    # Fill missing values if any
    base["mean_assessment_score"] = base["mean_assessment_score"].fillna(base["mean_assessment_score"].median())
    base["min_assessment_score"] = base["min_assessment_score"].fillna(base["min_assessment_score"].median())
    base["early_assessment_score"] = base["early_assessment_score"].fillna(base["mean_assessment_score"])
    base["score_volatility"] = base["score_volatility"].fillna(0.0)
    base["score_drop_w4_to_w12"] = base["score_drop_w4_to_w12"].fillna(0.0)
    base["score_trend_slope"] = base["score_trend_slope"].fillna(0.0)
    base["total_vle_clicks"] = base["total_vle_clicks"].fillna(0)
    base["avg_weekly_clicks"] = base["avg_weekly_clicks"].fillna(0)
    base["vle_click_std"] = base["vle_click_std"].fillna(0)
    base["vle_late_night_fraction"] = base["vle_late_night_fraction"].fillna(0)
    base["vle_zero_activity_weeks"] = base["vle_zero_activity_weeks"].fillna(0)
    base["vle_cv"] = base["vle_cv"].fillna(0.0)
    base["vle_clicks_slope"] = base["vle_clicks_slope"].fillna(0.0)
    base["vle_decay_ratio"] = base["vle_decay_ratio"].fillna(1.0)

    return base


def _validate_finite_numeric_columns(df: pd.DataFrame, cols: list, context: str):
    """Rejects NaN, +Inf, -Inf, or non-numeric values in required numeric columns."""
    for col in cols:
        if col not in df.columns:
            continue
        raw_series = df[col]
        if raw_series.isna().any():
            raise ValueError(
                f"Invalid non-finite value (NaN/missing) in '{col}' ({context})."
            )
        series = pd.to_numeric(raw_series, errors="coerce")
        if series.isna().any() or not np.isfinite(series.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Invalid non-finite value (+Inf, -Inf, or non-numeric) in '{col}' ({context})."
            )


def engineer_multimodal_features(
    master_df: pd.DataFrame,
    weekly_df: Optional[pd.DataFrame] = None,
    posts_df: Optional[pd.DataFrame] = None,
    strict: bool = True,
) -> pd.DataFrame:
    """
    Enriches master_df with additional trajectory and interaction features
    derived strictly from existing tables (no leakage).

    When strict=True (default for both training and serving):
    - Rejects NaN, +Inf, and -Inf in numeric inputs.
    - Rejects conflicting raw + precomputed inputs (e.g., both posts_df and sentiment_trend_slope).
    - Requires social/weekly trajectory features via raw tables or non-null precomputed values.
    """
    df = master_df.copy()

    if strict:
        _validate_finite_numeric_columns(
            df,
            [
                "mean_assessment_score",
                "min_assessment_score",
                "total_vle_clicks",
                "spsvi_score",
            ],
            context="student_features",
        )
        weekly_sids = set(weekly_df["id_student"].unique()) if (weekly_df is not None and not weekly_df.empty) else set()
        if not weekly_sids:
            if "late_term_spsvi_delta" not in df.columns or df["late_term_spsvi_delta"].isna().any():
                raise ValueError(
                    "Missing or non-finite (NaN) required weekly trajectory feature 'late_term_spsvi_delta': "
                    "provide 'weekly_df' (or 'weekly_records') or a pre-computed finite 'late_term_spsvi_delta'."
                )
            _validate_finite_numeric_columns(df, ["late_term_spsvi_delta"], context="student_features")
        else:
            missing_w_mask = ~df["id_student"].isin(weekly_sids)
            if missing_w_mask.any():
                if "late_term_spsvi_delta" not in df.columns or df.loc[missing_w_mask, "late_term_spsvi_delta"].isna().any():
                    raise ValueError(
                        "Missing or non-finite (NaN) required weekly trajectory feature 'late_term_spsvi_delta' for students without weekly_df."
                    )
            if "late_term_spsvi_delta" in df.columns:
                non_null_w = df[df["late_term_spsvi_delta"].notna()]
                if not non_null_w.empty:
                    _validate_finite_numeric_columns(non_null_w, ["late_term_spsvi_delta"], context="student_features")

        post_sids = set(posts_df["id_student"].unique()) if (posts_df is not None and not posts_df.empty and "sentiment_polarity" in posts_df.columns) else set()
        if not post_sids:
            if "sentiment_trend_slope" not in df.columns or df["sentiment_trend_slope"].isna().any():
                raise ValueError(
                    "Missing or non-finite (NaN) required social-behaviour feature 'sentiment_trend_slope': "
                    "provide 'posts_df' (or 'social_posts') or a pre-computed finite 'sentiment_trend_slope'. "
                    "Silent zero substitution is disabled."
                )
            _validate_finite_numeric_columns(df, ["sentiment_trend_slope"], context="student_features")
        else:
            missing_p_mask = ~df["id_student"].isin(post_sids)
            if missing_p_mask.any():
                if "sentiment_trend_slope" not in df.columns or df.loc[missing_p_mask, "sentiment_trend_slope"].isna().any():
                    raise ValueError(
                        "Missing or non-finite (NaN) required social-behaviour feature 'sentiment_trend_slope' for students without posts_df."
                    )
            if "sentiment_trend_slope" in df.columns:
                non_null_p = df[df["sentiment_trend_slope"].notna()]
                if not non_null_p.empty:
                    _validate_finite_numeric_columns(non_null_p, ["sentiment_trend_slope"], context="student_features")

    if "negative_post_ratio" in df.columns and "positive_post_ratio" in df.columns:
        df["neg_to_pos_post_ratio"] = (df["negative_post_ratio"] + 0.01) / (df["positive_post_ratio"] + 0.01)

    if "total_vle_clicks" in df.columns and "studied_credits" in df.columns:
        df["clicks_per_credit"] = df["total_vle_clicks"] / (df["studied_credits"].replace(0, 60))

    if weekly_df is not None and not weekly_df.empty:
        if strict:
            w_overlap = df["id_student"].isin(weekly_df["id_student"].unique())
            if "late_term_spsvi_delta" in df.columns and df.loc[w_overlap, "late_term_spsvi_delta"].notna().any():
                raise ValueError(
                    "Conflicting inputs: provide either 'weekly_df'/'weekly_records' OR precomputed "
                    "'late_term_spsvi_delta', not both."
                )
            _validate_finite_numeric_columns(weekly_df, ["week", "vle_clicks", "spsvi_weekly"], context="weekly_df")
        w_sorted = weekly_df.sort_values(["id_student", "week"])
        if "spsvi_weekly" in w_sorted.columns:
            deltas = {}
            for sid, grp in w_sorted.groupby("id_student"):
                early = grp[grp["week"] <= 4]["spsvi_weekly"].mean()
                late = grp[grp["week"] >= 9]["spsvi_weekly"].mean()
                deltas[sid] = float((late if pd.notna(late) else 0.0) - (early if pd.notna(early) else 0.0))
            mapped_delta = df["id_student"].map(deltas)
            if "late_term_spsvi_delta" in df.columns:
                df["late_term_spsvi_delta"] = df["late_term_spsvi_delta"].combine_first(mapped_delta).fillna(0.0)
            else:
                df["late_term_spsvi_delta"] = mapped_delta.fillna(0.0)

        if "vle_clicks" in w_sorted.columns and "vle_clicks_slope" not in df.columns:
            slopes = {}
            decays = {}
            zero_wks = {}
            for sid, grp in w_sorted.groupby("id_student"):
                wks = grp["week"].values.astype(float)
                clk = grp["vle_clicks"].values.astype(float)
                slopes[sid] = _compute_linear_slope(wks, clk)
                e_m = float(np.mean(clk[wks <= 4])) if np.any(wks <= 4) else 0.0
                l_m = float(np.mean(clk[wks >= 9])) if np.any(wks >= 9) else 0.0
                decays[sid] = float(l_m / (e_m + 1e-5))
                zero_wks[sid] = int(np.sum(clk < 10))
            df["vle_clicks_slope"] = df["id_student"].map(slopes).fillna(0.0)
            df["vle_decay_ratio"] = df["id_student"].map(decays).fillna(1.0)
            df["vle_zero_activity_weeks"] = df["id_student"].map(zero_wks).fillna(0)
    elif strict:
        if "late_term_spsvi_delta" not in df.columns or df["late_term_spsvi_delta"].isna().any():
            raise ValueError(
                "Missing required weekly trajectory feature 'late_term_spsvi_delta': "
                "provide 'weekly_df' (or 'weekly_records') or a pre-computed non-null 'late_term_spsvi_delta'."
            )

    if "vle_click_std" in df.columns and "total_vle_clicks" in df.columns and "vle_cv" not in df.columns:
        df["vle_cv"] = df["vle_click_std"] / ((df["total_vle_clicks"] / 12.0) + 1e-5)

    if posts_df is not None and not posts_df.empty and "sentiment_polarity" in posts_df.columns:
        if strict:
            p_overlap = df["id_student"].isin(posts_df["id_student"].unique())
            if "sentiment_trend_slope" in df.columns and df.loc[p_overlap, "sentiment_trend_slope"].notna().any():
                raise ValueError(
                    "Conflicting inputs: provide either 'posts_df'/'social_posts' OR precomputed "
                    "'sentiment_trend_slope', not both."
                )
            _validate_finite_numeric_columns(posts_df, ["week", "sentiment_polarity"], context="posts_df")
        wk_sent = posts_df.groupby(["id_student", "week"])["sentiment_polarity"].mean().reset_index()
        s_slopes = {}
        for sid, grp in wk_sent.groupby("id_student"):
            s_slopes[sid] = _compute_linear_slope(
                grp["week"].values.astype(float),
                grp["sentiment_polarity"].values.astype(float),
            )
        mapped_slope = df["id_student"].map(s_slopes)
        if "sentiment_trend_slope" in df.columns:
            df["sentiment_trend_slope"] = df["sentiment_trend_slope"].combine_first(mapped_slope).fillna(0.0)
        else:
            df["sentiment_trend_slope"] = mapped_slope.fillna(0.0)
    elif "sentiment_trend_slope" not in df.columns or df["sentiment_trend_slope"].isna().any():
        if strict:
            raise ValueError(
                "Missing required social-behaviour feature 'sentiment_trend_slope': "
                "provide 'posts_df' (or 'social_posts') or a pre-computed non-null 'sentiment_trend_slope'. "
                "Silent zero substitution is disabled."
            )
        df["sentiment_trend_slope"] = df.get("sentiment_trend_slope", pd.Series(0.0, index=df.index)).fillna(0.0)

    return df
