import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.explain.alerting import generate_student_alert_summary
from src.explain.shap_explainer import SocioAcadSHAPExplainer
from src.features.pipeline import LEAKAGE_COLUMNS
from src.features.preprocessor import engineer_multimodal_features
from src.utils.model_registry import load_production_bundle


@st.cache_data(ttl=300)
def load_all_datasets() -> Dict[str, Any]:
    """Loads all real processed/raw datasets and evaluation artifacts (leakage-stripped)."""
    master_path = Path("data/processed/master_student_features.csv")
    weekly_path = Path("data/processed/weekly_student_sequences.csv")
    posts_path = Path("data/synthetic/student_social_posts.csv")
    assess_path = Path("data/raw/studentAssessment.csv")
    vle_path = Path("data/raw/studentVle.csv")
    comp_path = Path("reports/metrics/model_comparison.csv")
    reports_path = Path("reports/metrics/classification_reports.json")
    shap_path = Path("reports/metrics/shap_global_importance.csv")
    reg_path = Path("reports/experiments/registry.csv")
    attn_path = Path("models/tea/tea_attention_weights.csv")

    master_df = pd.read_csv(master_path) if master_path.exists() else pd.DataFrame()
    if not master_df.empty and "latent_risk" in master_df.columns:
        master_df = master_df.drop(columns=["latent_risk"])

    weekly_df = pd.read_csv(weekly_path) if weekly_path.exists() else pd.DataFrame()
    posts_df = pd.read_csv(posts_path) if posts_path.exists() else pd.DataFrame()
    assess_df = pd.read_csv(assess_path) if assess_path.exists() else pd.DataFrame()
    vle_df = pd.read_csv(vle_path) if vle_path.exists() else pd.DataFrame()
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    shap_df = pd.read_csv(shap_path) if shap_path.exists() else pd.DataFrame()
    reg_df = pd.read_csv(reg_path) if reg_path.exists() else pd.DataFrame()
    attn_df = pd.read_csv(attn_path) if attn_path.exists() else pd.DataFrame()

    cls_reports = {}
    if reports_path.exists():
        with open(reports_path, "r", encoding="utf-8") as f:
            cls_reports = json.load(f)

    return {
        "master_df": master_df,
        "weekly_df": weekly_df,
        "posts_df": posts_df,
        "assess_df": assess_df,
        "vle_df": vle_df,
        "comp_df": comp_df,
        "cls_reports": cls_reports,
        "shap_df": shap_df,
        "reg_df": reg_df,
        "attn_df": attn_df,
    }


@st.cache_resource
def load_inference_engine() -> Optional[Dict[str, Any]]:
    """Loads the versioned production bundle + SHAP explainer."""
    try:
        bundle = load_production_bundle()
        explainer = SocioAcadSHAPExplainer(
            model=bundle["model"],
            feature_names=bundle["pipeline"].feature_names_out_,
        )
        explainer.fit(bundle["shap_background"])
        return {"bundle": bundle, "explainer": explainer}
    except Exception:
        return None


def score_students_live(
    df: pd.DataFrame,
    engine: Dict[str, Any],
    threshold_override: Optional[float] = None,
    weekly_df: Optional[pd.DataFrame] = None,
    posts_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Scores a student DataFrame using the production preprocessing + model + calibrator."""
    bundle = engine["bundle"]
    enriched = engineer_multimodal_features(df, weekly_df=weekly_df, posts_df=posts_df, strict=True)
    X_trans = bundle["pipeline"].transform(enriched)
    raw_probs = bundle["model"].predict_proba(X_trans)[:, 1]
    cal_probs = bundle["calibrator"].predict_proba(raw_probs.reshape(-1, 1))[:, 1]
    tau = threshold_override if threshold_override is not None else bundle["threshold"]

    out = enriched.copy()
    out["predicted_risk_prob"] = np.round(cal_probs, 4)
    out["predicted_at_risk"] = (cal_probs >= tau).astype(int)
    out["risk_tier"] = np.where(
        cal_probs >= 0.70, "CRITICAL", np.where(cal_probs >= 0.45, "MODERATE", "ON_TRACK")
    )
    return out


def predict_single_with_explanation(
    payload_dict: Dict[str, Any],
    engine: Dict[str, Any],
    persona: str = "Adaptive Profile",
    threshold_override: Optional[float] = None,
    weekly_df: Optional[pd.DataFrame] = None,
    posts_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Runs single-student prediction + local SHAP explanation + personalized recommendation."""
    bundle = engine["bundle"]
    explainer = engine["explainer"]
    df = pd.DataFrame([payload_dict])
    enriched = engineer_multimodal_features(df, weekly_df=weekly_df, posts_df=posts_df, strict=True)
    X_trans = bundle["pipeline"].transform(enriched)
    raw_prob = float(bundle["model"].predict_proba(X_trans)[:, 1][0])
    cal_prob = float(bundle["calibrator"].predict_proba(np.array([[raw_prob]]))[:, 1][0])
    tau = threshold_override if threshold_override is not None else bundle["threshold"]

    expl = explainer.explain_student(X_trans[0], top_k=6)
    alert = generate_student_alert_summary(
        student_id=int(payload_dict.get("id_student", 0)),
        risk_probability=cal_prob,
        persona=persona,
        top_risk_drivers=expl["top_risk_drivers"],
        top_protective_factors=expl["top_protective_factors"],
    )
    confidence = float(abs(cal_prob - tau) / max(tau, 1.0 - tau))
    return {
        "risk_probability": cal_prob,
        "predicted_at_risk": int(cal_prob >= tau),
        "risk_tier": "CRITICAL" if cal_prob >= 0.70 else ("MODERATE" if cal_prob >= 0.45 else "ON_TRACK"),
        "confidence": min(1.0, round(0.5 + 0.5 * confidence, 3)),
        "threshold_used": tau,
        "explanation": expl,
        "alert": alert,
    }


def validate_batch_csv(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validates uploaded CSV columns and numeric ranges for batch prediction."""
    required = ["mean_assessment_score", "min_assessment_score", "total_vle_clicks", "spsvi_score"]
    errors = []
    if df.empty:
        errors.append("Uploaded CSV contains 0 rows.")
        return False, errors
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
    for col in required:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Column '{col}' must be numeric.")
    if "mean_assessment_score" in df.columns:
        bad = df[(df["mean_assessment_score"] < 0) | (df["mean_assessment_score"] > 100)]
        if len(bad) > 0:
            errors.append(f"{len(bad)} row(s) have mean_assessment_score outside [0, 100].")
    if "spsvi_score" in df.columns:
        bad = df[(df["spsvi_score"] < 0) | (df["spsvi_score"] > 1)]
        if len(bad) > 0:
            errors.append(f"{len(bad)} row(s) have spsvi_score outside [0, 1].")
    return len(errors) == 0, errors


def generate_excel_bytes(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Exports one or more DataFrames to an Excel (.xlsx) byte buffer."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
    buf.seek(0)
    return buf.getvalue()


def generate_pdf_bytes(title: str, subtitle: str, sections: List[Tuple[str, List[str]]]) -> bytes:
    """Generates a clean academic report PDF using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    w = pdf.epw
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(w, 10, title.encode("latin-1", "replace").decode("latin-1"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(115, 120, 115)
    pdf.cell(w, 7, subtitle.encode("latin-1", "replace").decode("latin-1"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    for heading, lines in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(23, 23, 23)
        pdf.cell(w, 8, heading.encode("latin-1", "replace").decode("latin-1"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        for line in lines:
            clean = line.encode("latin-1", "replace").decode("latin-1")
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(w, 6, clean, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

    return bytes(pdf.output())
