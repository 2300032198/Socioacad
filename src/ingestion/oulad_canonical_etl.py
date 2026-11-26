"""Canonical OULAD v2.4.1 multi-horizon cutoff-safe ETL (Phase 7.5.4 Stage S2).

Implements:
- OD-01: Multi-horizon cutoffs at Day 28, Day 56 (primary), and Day 84.
- OD-02: Exclusion of pre-cutoff withdrawals (date_unregistration <= T_cut) from
         the primary early-warning cohort, preserved in separate sensitivity tables.
- OD-03: Binary target is_at_risk (Fail / post-cutoff Withdrawn = 1 vs Pass / Distinction = 0)
         with raw final_result preserved as an audit/disaggregation column.
- OD-04: Strict separation of protected demographic attributes + highest_education
         into fairness_metadata.parquet only.
- Chunked streaming over studentVle.csv for bounded-memory deterministic aggregation.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

DEFAULT_RAW_DIR = Path("data/oulad_canonical")
DEFAULT_OUT_DIR = Path("data/processed/oulad_canonical")
CUTOFF_HORIZONS: Tuple[int, ...] = (28, 56, 84)
VLE_CHUNK_SIZE: int = 500_000

REQUIRED_CANONICAL_FILES: Tuple[str, ...] = (
    "assessments.csv",
    "courses.csv",
    "studentAssessment.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentVle.csv",
    "vle.csv",
)

PROTECTED_DEMOGRAPHIC_COLUMNS: Tuple[str, ...] = (
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
)

KEY_COLUMNS: Tuple[str, ...] = ("code_module", "code_presentation", "id_student")

TOP_ACTIVITY_TYPES: Tuple[str, ...] = (
    "oucontent",
    "forumng",
    "quiz",
    "resource",
    "subpage",
    "homepage",
    "url",
    "ouwiki",
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _validate_unique_key(df: pd.DataFrame, keys: Iterable[str], name: str) -> None:
    """Assert that the given key columns uniquely identify rows in df."""
    key_list = list(keys)
    dups = int(df.duplicated(subset=key_list).sum())
    if dups > 0:
        raise ValueError(f"{name} has {dups} duplicate rows on key {key_list}")


def _load_static_tables(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load and validate all 6 non-streaming OULAD canonical CSVs."""
    for fname in REQUIRED_CANONICAL_FILES:
        fpath = raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required canonical OULAD file: {fpath}")

    tables = {
        "assessments": pd.read_csv(raw_dir / "assessments.csv", na_values=["?"]),
        "courses": pd.read_csv(raw_dir / "courses.csv", na_values=["?"]),
        "studentAssessment": pd.read_csv(raw_dir / "studentAssessment.csv", na_values=["?"]),
        "studentInfo": pd.read_csv(raw_dir / "studentInfo.csv", na_values=["?"]),
        "studentRegistration": pd.read_csv(raw_dir / "studentRegistration.csv", na_values=["?"]),
        "vle": pd.read_csv(raw_dir / "vle.csv", na_values=["?"]),
    }

    _validate_unique_key(tables["studentInfo"], KEY_COLUMNS, "studentInfo.csv")
    _validate_unique_key(tables["studentRegistration"], KEY_COLUMNS, "studentRegistration.csv")
    _validate_unique_key(tables["courses"], ["code_module", "code_presentation"], "courses.csv")
    _validate_unique_key(tables["assessments"], ["id_assessment"], "assessments.csv")
    _validate_unique_key(tables["vle"], ["id_site"], "vle.csv")

    return tables


def _build_assessment_features(
    student_assessment: pd.DataFrame,
    assessments: pd.DataFrame,
    t_cut: int,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Compute strictly cutoff-filtered assessment features for date_submitted <= t_cut."""
    merged = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "assessment_type", "date", "weight"]],
        on="id_assessment",
        how="left",
        validate="many_to_one",
    )
    filtered = merged.loc[merged["date_submitted"] <= t_cut].copy()
    max_date_observed = int(filtered["date_submitted"].max()) if len(filtered) > 0 else -999999
    if len(filtered) > 0 and max_date_observed > t_cut:
        raise AssertionError(f"Assessment leakage detected: max date_submitted {max_date_observed} > {t_cut}")

    filtered["score_num"] = pd.to_numeric(filtered["score"], errors="coerce")
    filtered["weight_num"] = pd.to_numeric(filtered["weight"], errors="coerce").fillna(0.0)
    filtered["due_date_num"] = pd.to_numeric(filtered["date"], errors="coerce")
    filtered["weighted_score_term"] = filtered["score_num"].fillna(0.0) * filtered["weight_num"]
    filtered["valid_weight"] = np.where(filtered["score_num"].notna(), filtered["weight_num"], 0.0)
    filtered["submission_delay"] = filtered["date_submitted"] - filtered["due_date_num"]
    filtered["is_late"] = (
        filtered["due_date_num"].notna() & (filtered["date_submitted"] > filtered["due_date_num"])
    ).astype(float)

    grouped = filtered.groupby(list(KEY_COLUMNS), as_index=False).agg(
        assessments_submitted_count=("id_assessment", "count"),
        mean_assessment_score=("score_num", "mean"),
        min_assessment_score=("score_num", "min"),
        max_assessment_score=("score_num", "max"),
        _weighted_score_sum=("weighted_score_term", "sum"),
        _valid_weight_sum=("valid_weight", "sum"),
        avg_submission_delay=("submission_delay", "mean"),
        late_submission_ratio=("is_late", "mean"),
        banked_assessment_count=("is_banked", "sum"),
    )

    grouped["weighted_assessment_score"] = np.where(
        grouped["_valid_weight_sum"] > 0.0,
        grouped["_weighted_score_sum"] / grouped["_valid_weight_sum"],
        0.0,
    )
    grouped = grouped.drop(columns=["_weighted_score_sum", "_valid_weight_sum"])
    grouped["has_submitted_assessment"] = (grouped["assessments_submitted_count"] > 0).astype(int)

    audit = {
        "rows_filtered": int(len(filtered)),
        "max_date_submitted_observed": max_date_observed,
    }
    return grouped, audit


def _stream_vle_features(
    student_vle_path: Path,
    vle_table: pd.DataFrame,
    cutoffs: Tuple[int, ...] = CUTOFF_HORIZONS,
    chunk_size: int = VLE_CHUNK_SIZE,
) -> Tuple[Dict[int, pd.DataFrame], Dict[int, Dict[str, int]]]:
    """Stream studentVle.csv in chunks and aggregate cutoff-safe VLE features for all horizons."""
    site_to_activity = dict(zip(vle_table["id_site"].astype(int), vle_table["activity_type"].astype(str)))

    # Accumulators per horizon
    agg_frames: Dict[int, List[pd.DataFrame]] = {t: [] for t in cutoffs}
    day_frames: Dict[int, List[pd.DataFrame]] = {t: [] for t in cutoffs}
    site_frames: Dict[int, List[pd.DataFrame]] = {t: [] for t in cutoffs}
    activity_frames: Dict[int, List[pd.DataFrame]] = {t: [] for t in cutoffs}
    max_date_observed: Dict[int, int] = {t: -999999 for t in cutoffs}
    rows_seen_per_cutoff: Dict[int, int] = {t: 0 for t in cutoffs}
    total_raw_rows = 0

    reader = pd.read_csv(
        student_vle_path,
        na_values=["?"],
        chunksize=chunk_size,
        dtype={
            "code_module": "string",
            "code_presentation": "string",
            "id_student": "int64",
            "id_site": "int64",
            "date": "int64",
            "sum_click": "int64",
        },
    )

    for chunk in reader:
        total_raw_rows += len(chunk)
        chunk["activity_type"] = chunk["id_site"].map(site_to_activity).fillna("other")
        chunk["click_sq"] = chunk["sum_click"].astype("float64") ** 2

        for t_cut in cutoffs:
            sub = chunk.loc[chunk["date"] <= t_cut]
            if len(sub) == 0:
                continue

            rows_seen_per_cutoff[t_cut] += int(len(sub))
            chunk_max = int(sub["date"].max())
            if chunk_max > t_cut:
                raise AssertionError(f"VLE leakage detected: chunk max date {chunk_max} > {t_cut}")
            if chunk_max > max_date_observed[t_cut]:
                max_date_observed[t_cut] = chunk_max

            sub_pre = sub["sum_click"].where(sub["date"] < 0, 0)
            sub_14d = sub["sum_click"].where(sub["date"] > (t_cut - 14), 0)
            sub_7d = sub["sum_click"].where(sub["date"] > (t_cut - 7), 0)

            work = pd.DataFrame({
                "code_module": sub["code_module"].astype(str),
                "code_presentation": sub["code_presentation"].astype(str),
                "id_student": sub["id_student"],
                "sum_click": sub["sum_click"],
                "click_sq": sub["click_sq"],
                "pre_start_clicks": sub_pre,
                "recent_14d_clicks": sub_14d,
                "recent_7d_clicks": sub_7d,
                "record_count": 1,
            })

            g = work.groupby(list(KEY_COLUMNS), as_index=False, sort=False).sum()
            agg_frames[t_cut].append(g)

            # Deduplicate (student, date) and (student, id_site) within chunk to bound memory
            d_uniq = sub[["code_module", "code_presentation", "id_student", "date"]].drop_duplicates()
            d_uniq["code_module"] = d_uniq["code_module"].astype(str)
            d_uniq["code_presentation"] = d_uniq["code_presentation"].astype(str)
            day_frames[t_cut].append(d_uniq)

            s_uniq = sub[["code_module", "code_presentation", "id_student", "id_site"]].drop_duplicates()
            s_uniq["code_module"] = s_uniq["code_module"].astype(str)
            s_uniq["code_presentation"] = s_uniq["code_presentation"].astype(str)
            site_frames[t_cut].append(s_uniq)

            act_sub = sub.loc[sub["activity_type"].isin(TOP_ACTIVITY_TYPES), [
                "code_module", "code_presentation", "id_student", "activity_type", "sum_click"
            ]].copy()
            if len(act_sub) > 0:
                act_sub["code_module"] = act_sub["code_module"].astype(str)
                act_sub["code_presentation"] = act_sub["code_presentation"].astype(str)
                act_g = act_sub.groupby(
                    ["code_module", "code_presentation", "id_student", "activity_type"],
                    as_index=False,
                    sort=False,
                )["sum_click"].sum()
                activity_frames[t_cut].append(act_g)

    results: Dict[int, pd.DataFrame] = {}
    audits: Dict[int, Dict[str, int]] = {}

    for t_cut in cutoffs:
        if agg_frames[t_cut]:
            combined = pd.concat(agg_frames[t_cut], ignore_index=True)
            vle_df = combined.groupby(list(KEY_COLUMNS), as_index=False).sum()
            vle_df["avg_clicks_per_record"] = vle_df["sum_click"] / vle_df["record_count"].clip(lower=1)
            mean_sq = vle_df["click_sq"] / vle_df["record_count"].clip(lower=1)
            var = (mean_sq - (vle_df["avg_clicks_per_record"] ** 2)).clip(lower=0.0)
            vle_df["vle_click_std"] = np.sqrt(var)
            vle_df = vle_df.rename(columns={"sum_click": "total_vle_clicks", "record_count": "vle_interaction_records"})
            vle_df = vle_df.drop(columns=["click_sq"])

            days_all = pd.concat(day_frames[t_cut], ignore_index=True).drop_duplicates()
            days_cnt = days_all.groupby(list(KEY_COLUMNS), as_index=False)["date"].count().rename(
                columns={"date": "active_vle_days"}
            )
            sites_all = pd.concat(site_frames[t_cut], ignore_index=True).drop_duplicates()
            sites_cnt = sites_all.groupby(list(KEY_COLUMNS), as_index=False)["id_site"].count().rename(
                columns={"id_site": "unique_vle_sites"}
            )

            vle_df = vle_df.merge(days_cnt, on=list(KEY_COLUMNS), how="left")
            vle_df = vle_df.merge(sites_cnt, on=list(KEY_COLUMNS), how="left")
            vle_df["avg_clicks_per_active_day"] = vle_df["total_vle_clicks"] / vle_df["active_vle_days"].clip(lower=1)

            if activity_frames[t_cut]:
                act_all = pd.concat(activity_frames[t_cut], ignore_index=True)
                act_sum = act_all.groupby(
                    ["code_module", "code_presentation", "id_student", "activity_type"],
                    as_index=False,
                )["sum_click"].sum()
                act_piv = act_sum.pivot(
                    index=list(KEY_COLUMNS),
                    columns="activity_type",
                    values="sum_click",
                ).fillna(0.0)
                for act in TOP_ACTIVITY_TYPES:
                    col_name = f"clicks_{act}"
                    if act in act_piv.columns:
                        act_piv[col_name] = act_piv[act]
                    else:
                        act_piv[col_name] = 0.0
                act_piv = act_piv[[f"clicks_{a}" for a in TOP_ACTIVITY_TYPES]].reset_index()
                vle_df = vle_df.merge(act_piv, on=list(KEY_COLUMNS), how="left")
            else:
                for act in TOP_ACTIVITY_TYPES:
                    vle_df[f"clicks_{act}"] = 0.0
        else:
            vle_df = pd.DataFrame(columns=list(KEY_COLUMNS))

        results[t_cut] = vle_df
        audits[t_cut] = {
            "total_raw_vle_rows_streamed": int(total_raw_rows),
            "rows_filtered_le_cutoff": int(rows_seen_per_cutoff[t_cut]),
            "max_vle_date_observed": int(max_date_observed[t_cut]),
        }

    return results, audits


def run_canonical_etl(
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    cutoffs: Tuple[int, ...] = CUTOFF_HORIZONS,
    chunk_size: int = VLE_CHUNK_SIZE,
) -> Dict[str, object]:
    """Execute full canonical OULAD ETL and persist cutoff cohorts, metadata, and provenance manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = _load_static_tables(raw_dir)

    student_info = tables["studentInfo"]
    student_reg = tables["studentRegistration"]
    courses = tables["courses"]

    # Base enrollment table (32,593 rows)
    base = student_info.merge(
        student_reg,
        on=list(KEY_COLUMNS),
        how="inner",
        validate="one_to_one",
    ).merge(
        courses,
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )
    if len(base) != len(student_info):
        raise ValueError(f"Base join row mismatch: {len(base)} != {len(student_info)}")

    # Deterministic row ordering
    base = base.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)

    # OD-04: Save protected demographic columns exclusively in fairness_metadata.parquet
    fairness_cols = list(KEY_COLUMNS) + list(PROTECTED_DEMOGRAPHIC_COLUMNS) + ["final_result"]
    fairness_df = base[fairness_cols].copy()
    fairness_path = out_dir / "fairness_metadata.parquet"
    fairness_df.to_parquet(fairness_path, index=False, compression="snappy")

    # Strip protected demographic columns from predictive base
    base_non_demo = base.drop(columns=list(PROTECTED_DEMOGRAPHIC_COLUMNS)).copy()
    base_non_demo["is_at_risk"] = base_non_demo["final_result"].isin(["Fail", "Withdrawn"]).astype(int)

    # Stream studentVle.csv once across all cutoffs
    vle_by_cutoff, vle_audits = _stream_vle_features(
        raw_dir / "studentVle.csv",
        tables["vle"],
        cutoffs=cutoffs,
        chunk_size=chunk_size,
    )

    horizon_summaries: Dict[str, object] = {}
    output_checksums: Dict[str, str] = {
        "fairness_metadata.parquet": compute_sha256(fairness_path)
    }

    for t_cut in cutoffs:
        assess_df, assess_audit = _build_assessment_features(
            tables["studentAssessment"], tables["assessments"], t_cut=t_cut
        )
        vle_df = vle_by_cutoff[t_cut]

        # Ensure registration date is cutoff-safe (mask rare post-cutoff registrations if any)
        cohort_all = base_non_demo.copy()
        cohort_all["date_registration"] = np.where(
            cohort_all["date_registration"].notna() & (cohort_all["date_registration"] <= t_cut),
            cohort_all["date_registration"],
            np.nan,
        )

        cohort_all = cohort_all.merge(assess_df, on=list(KEY_COLUMNS), how="left")
        cohort_all = cohort_all.merge(vle_df, on=list(KEY_COLUMNS), how="left")

        # Fill zero-activity missing values cleanly (0 clicks / 0 submissions before T_cut)
        zero_fill_cols = [
            "assessments_submitted_count",
            "mean_assessment_score",
            "min_assessment_score",
            "max_assessment_score",
            "weighted_assessment_score",
            "avg_submission_delay",
            "late_submission_ratio",
            "banked_assessment_count",
            "has_submitted_assessment",
            "total_vle_clicks",
            "vle_interaction_records",
            "pre_start_clicks",
            "recent_14d_clicks",
            "recent_7d_clicks",
            "avg_clicks_per_record",
            "vle_click_std",
            "active_vle_days",
            "unique_vle_sites",
            "avg_clicks_per_active_day",
        ] + [f"clicks_{a}" for a in TOP_ACTIVITY_TYPES]

        for col in zero_fill_cols:
            if col in cohort_all.columns:
                cohort_all[col] = cohort_all[col].fillna(0.0)

        int_cols = [
            "assessments_submitted_count",
            "banked_assessment_count",
            "has_submitted_assessment",
            "vle_interaction_records",
            "active_vle_days",
            "unique_vle_sites",
        ]
        for col in int_cols:
            if col in cohort_all.columns:
                cohort_all[col] = cohort_all[col].astype("int64")

        cohort_all["has_vle_activity"] = (cohort_all["total_vle_clicks"] > 0).astype(int)

        # Verify zero demographic leakage
        leaked_demo = set(PROTECTED_DEMOGRAPHIC_COLUMNS).intersection(cohort_all.columns)
        if leaked_demo:
            raise AssertionError(f"Protected demographic columns leaked into T{t_cut} cohort: {leaked_demo}")

        # OD-02: Separate pre-cutoff withdrawals (date_unregistration <= t_cut)
        pre_mask = cohort_all["date_unregistration"].notna() & (cohort_all["date_unregistration"] <= t_cut)
        primary_df = cohort_all.loc[~pre_mask].sort_values(list(KEY_COLUMNS)).reset_index(drop=True)
        pre_df = cohort_all.loc[pre_mask].sort_values(list(KEY_COLUMNS)).reset_index(drop=True)

        # Explicit cutoff boundary check on primary cohort
        if len(primary_df) > 0:
            unreg_non_null = primary_df["date_unregistration"].dropna()
            if len(unreg_non_null) > 0 and (unreg_non_null <= t_cut).any():
                raise AssertionError(f"Pre-cutoff withdrawal leakage in primary cohort T{t_cut}")

        if len(primary_df) + len(pre_df) != len(base):
            raise AssertionError(
                f"Partition mismatch at T{t_cut}: {len(primary_df)} + {len(pre_df)} != {len(base)}"
            )

        primary_path = out_dir / f"cohort_t{t_cut}.parquet"
        pre_path = out_dir / f"pre_cutoff_withdrawn_t{t_cut}.parquet"
        primary_df.to_parquet(primary_path, index=False, compression="snappy")
        pre_df.to_parquet(pre_path, index=False, compression="snappy")

        output_checksums[primary_path.name] = compute_sha256(primary_path)
        output_checksums[pre_path.name] = compute_sha256(pre_path)

        horizon_summaries[f"T{t_cut}"] = {
            "cutoff_day": t_cut,
            "primary_rows": int(len(primary_df)),
            "pre_cutoff_withdrawn_rows": int(len(pre_df)),
            "total_rows": int(len(primary_df) + len(pre_df)),
            "primary_at_risk_count": int(primary_df["is_at_risk"].sum()),
            "primary_at_risk_rate": round(float(primary_df["is_at_risk"].mean()), 6),
            "primary_final_result_counts": {
                str(k): int(v) for k, v in primary_df["final_result"].value_counts().to_dict().items()
            },
            "feature_column_count": int(primary_df.shape[1]),
            "assessment_audit": assess_audit,
            "vle_audit": vle_audits[t_cut],
        }

    input_checksums = {
        fname: compute_sha256(raw_dir / fname) for fname in REQUIRED_CANONICAL_FILES
    }

    manifest = {
        "schema_version": "1.0.0",
        "phase": "7.5.4-S2",
        "dataset": "OULAD_UCI_349_v2.4.1",
        "cutoffs": list(cutoffs),
        "primary_horizon": 56,
        "protected_demographics_excluded_from_cohorts": list(PROTECTED_DEMOGRAPHIC_COLUMNS),
        "fairness_metadata_rows": int(len(fairness_df)),
        "input_checksums_sha256": input_checksums,
        "output_checksums_sha256": output_checksums,
        "horizons": horizon_summaries,
    }

    manifest_path = out_dir / "etl_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = run_canonical_etl()
    print(json.dumps({
        "phase": result["phase"],
        "fairness_metadata_rows": result["fairness_metadata_rows"],
        "horizons": {
            k: {
                "primary_rows": v["primary_rows"],
                "pre_cutoff_withdrawn_rows": v["pre_cutoff_withdrawn_rows"],
                "primary_at_risk_rate": v["primary_at_risk_rate"],
                "max_vle_date_observed": v["vle_audit"]["max_vle_date_observed"],
                "max_date_submitted_observed": v["assessment_audit"]["max_date_submitted_observed"],
            }
            for k, v in result["horizons"].items()
        },
    }, indent=2))
