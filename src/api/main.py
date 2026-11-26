import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import (
    AlertStatusUpdateRequest,
    BatchPredictionRequest,
    InterventionCreateRequest,
    InterventionUpdateRequest,
    NotificationPreferenceRequest,
    PredictionResponse,
    StudentFeaturePayload,
)
from src.explain.alerting import generate_student_alert_summary
from src.explain.database import SupportDatabase
from src.explain.risk_engine import (
    classify_risk_tier,
    compute_prediction_uncertainty,
    compute_validated_thresholds,
    detect_warning_indicators,
    evaluate_subgroup_fairness,
    generate_evidence_recommendations,
)
from src.explain.shap_explainer import SocioAcadSHAPExplainer
from src.features.preprocessor import engineer_multimodal_features
from src.utils.model_registry import load_production_bundle

app = FastAPI(
    title="SocioAcad-Net Academic Intelligence API",
    version="1.1.0",
    description="Leakage-free student risk prediction, model evaluation metrics, and SHAP explainability service.",
)

_BUNDLE_CACHE: Optional[Dict[str, Any]] = None
_SHAP_CACHE: Optional[SocioAcadSHAPExplainer] = None


def _get_bundle() -> Dict[str, Any]:
    global _BUNDLE_CACHE, _SHAP_CACHE
    if _BUNDLE_CACHE is None:
        try:
            _BUNDLE_CACHE = load_production_bundle()
            _SHAP_CACHE = SocioAcadSHAPExplainer(
                model=_BUNDLE_CACHE["model"],
                feature_names=_BUNDLE_CACHE["pipeline"].feature_names_out_,
            )
            _SHAP_CACHE.fit(_BUNDLE_CACHE["shap_background"])
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=f"Model bundle not available: {exc}")
    return _BUNDLE_CACHE


def _extract_payload_tables(payloads):
    """Extracts student DataFrame plus optional posts_df and weekly_df isolated per batch row."""
    rows = []
    post_rows = []
    weekly_rows = []
    for idx, p in enumerate(payloads):
        d = p.model_dump()
        sid = d.get("id_student") if d.get("id_student") is not None else idx
        d["_orig_id_student"] = sid
        d["id_student"] = idx
        posts = d.pop("social_posts", None)
        weeks = d.pop("weekly_records", None)
        rows.append(d)
        if posts:
            for item in posts:
                item["id_student"] = idx
                post_rows.append(item)
        if weeks:
            for item in weeks:
                item["id_student"] = idx
                weekly_rows.append(item)
    df = pd.DataFrame(rows)
    posts_df = pd.DataFrame(post_rows) if post_rows else None
    weekly_df = pd.DataFrame(weekly_rows) if weekly_rows else None
    return df, weekly_df, posts_df


def _score_dataframe(
    df: pd.DataFrame,
    bundle: Dict[str, Any],
    weekly_df: Optional[pd.DataFrame] = None,
    posts_df: Optional[pd.DataFrame] = None,
):
    try:
        enriched = engineer_multimodal_features(df, weekly_df=weekly_df, posts_df=posts_df, strict=True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    if "_orig_id_student" in enriched.columns:
        enriched["id_student"] = enriched.pop("_orig_id_student")
    X_trans = bundle["pipeline"].transform(enriched)
    raw_prob = bundle["model"].predict_proba(X_trans)[:, 1]
    cal_prob = bundle["calibrator"].predict_proba(raw_prob.reshape(-1, 1))[:, 1]
    return X_trans, cal_prob, enriched


def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "CRITICAL"
    if prob >= 0.45:
        return "MODERATE"
    return "ON_TRACK"


@app.get("/health")
def health():
    try:
        bundle = _get_bundle()
        return {
            "status": "healthy",
            "model_version": bundle["version"],
            "best_model": bundle["manifest"].get("best_deployable_model"),
            "feature_count": bundle["manifest"].get("feature_count"),
        }
    except HTTPException as exc:
        return {"status": "degraded", "detail": exc.detail}


@app.post("/predict", response_model=PredictionResponse)
def predict_single(payload: StudentFeaturePayload):
    bundle = _get_bundle()
    df, weekly_df, posts_df = _extract_payload_tables([payload])
    X_trans, probs, _ = _score_dataframe(df, bundle, weekly_df=weekly_df, posts_df=posts_df)
    prob = float(probs[0])
    threshold = bundle["threshold"]
    pred = int(prob >= threshold)
    expl = _SHAP_CACHE.explain_student(X_trans[0], top_k=4)
    alert = generate_student_alert_summary(
        student_id=payload.id_student or 0,
        risk_probability=prob,
        persona="Adaptive Profile",
        top_risk_drivers=expl["top_risk_drivers"],
        top_protective_factors=expl["top_protective_factors"],
    )
    return PredictionResponse(
        id_student=payload.id_student or 0,
        risk_probability=round(prob, 4),
        is_at_risk_predicted=pred,
        risk_tier=_risk_tier(prob),
        threshold_used=threshold,
        model_version=bundle["version"],
        alert_summary=alert,
    )


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    bundle = _get_bundle()
    df, weekly_df, posts_df = _extract_payload_tables(request.students)
    _, probs, _ = _score_dataframe(df, bundle, weekly_df=weekly_df, posts_df=posts_df)
    threshold = bundle["threshold"]
    results = []
    for s, p in zip(request.students, probs):
        pf = float(p)
        results.append({
            "id_student": s.id_student or 0,
            "risk_probability": round(pf, 4),
            "is_at_risk_predicted": int(pf >= threshold),
            "risk_tier": _risk_tier(pf),
        })
    return {
        "count": len(results),
        "at_risk_count": sum(r["is_at_risk_predicted"] for r in results),
        "model_version": bundle["version"],
        "predictions": results,
    }


@app.post("/explain/predict")
def explain_prediction(payload: StudentFeaturePayload):
    bundle = _get_bundle()
    df, weekly_df, posts_df = _extract_payload_tables([payload])
    X_trans, probs, _ = _score_dataframe(df, bundle, weekly_df=weekly_df, posts_df=posts_df)
    prob = float(probs[0])
    expl = _SHAP_CACHE.explain_student(X_trans[0], top_k=6)
    return {
        "id_student": payload.id_student or 0,
        "risk_probability": round(prob, 4),
        "risk_tier": _risk_tier(prob),
        "positive_contributing_factors": expl["top_risk_drivers"],
        "negative_contributing_factors": expl["top_protective_factors"],
        "disclaimer": expl["disclaimer"],
    }


@app.get("/models/metrics")
def get_model_metrics():
    reports_path = Path("reports/metrics/classification_reports.json")
    if not reports_path.exists():
        raise HTTPException(status_code=404, detail="Classification reports not found. Run training pipeline first.")
    with open(reports_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/models/comparison")
def get_model_comparison():
    comp_path = Path("reports/metrics/model_comparison.csv")
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail="Model comparison table not found.")
    df = pd.read_csv(comp_path)
    return {"models": df.to_dict(orient="records")}


@app.get("/explain/importance")
def get_global_feature_importance():
    imp_path = Path("reports/metrics/shap_global_importance.csv")
    if not imp_path.exists():
        raise HTTPException(status_code=404, detail="Global SHAP importance file not found.")
    df = pd.read_csv(imp_path)
    return {
        "disclaimer": "Global SHAP values reflect statistical feature associations, not proven causal effects.",
        "features": df.to_dict(orient="records"),
    }


@app.get("/training/status")
def get_training_status():
    reg_path = Path("reports/experiments/registry.csv")
    latest_bundle = None
    try:
        latest_bundle = _get_bundle()["manifest"]
    except HTTPException:
        pass
    history = pd.read_csv(reg_path).tail(20).to_dict(orient="records") if reg_path.exists() else []
    return {
        "status": "ready" if latest_bundle else "untrained",
        "latest_release": latest_bundle,
        "recent_experiments": history,
    }


_DB = SupportDatabase()


@app.post("/risk/assess")
def assess_student_risk(payload: StudentFeaturePayload):
    bundle = _get_bundle()
    df, weekly_df, posts_df = _extract_payload_tables([payload])
    _, probs, enriched = _score_dataframe(df, bundle, weekly_df=weekly_df, posts_df=posts_df)
    cal_prob = float(probs[0])
    tau = bundle["threshold"]

    row_dict = enriched.iloc[0].to_dict()
    thresholds = {"low_max": tau, "moderate_max": min(0.65, round(tau + 0.22, 2)), "high_max": min(0.85, round(tau + 0.44, 2))}
    tier = classify_risk_tier(cal_prob, thresholds)
    uncertainty = compute_prediction_uncertainty(cal_prob, tau)
    indicators = detect_warning_indicators(row_dict)
    recommendations = generate_evidence_recommendations(row_dict, indicators, tier)

    return {
        "id_student": payload.id_student or 0,
        "risk_probability": round(cal_prob, 4),
        "risk_tier": tier,
        "validated_thresholds": thresholds,
        "uncertainty": uncertainty,
        "warning_indicators": indicators,
        "recommendations": recommendations,
        "advisory_only": True,
    }


def _load_cohort_tables():
    master_path = Path("data/processed/master_student_features.csv")
    if not master_path.exists():
        raise HTTPException(status_code=404, detail="Master dataset not found.")
    weekly_path = Path("data/processed/weekly_student_sequences.csv")
    posts_path = Path("data/synthetic/student_social_posts.csv")
    df = pd.read_csv(master_path).drop(columns=["latent_risk", "socioacad_risk_prob"], errors="ignore")
    weekly_df = pd.read_csv(weekly_path) if weekly_path.exists() else None
    posts_df = pd.read_csv(posts_path) if posts_path.exists() else None
    return df, weekly_df, posts_df


@app.get("/fairness/audit")
def get_fairness_audit():
    bundle = _get_bundle()
    df, weekly_df, posts_df = _load_cohort_tables()
    _, probs, enriched = _score_dataframe(df, bundle, weekly_df=weekly_df, posts_df=posts_df)
    enriched["predicted_risk_prob"] = probs
    return evaluate_subgroup_fairness(enriched, threshold=bundle["threshold"])


@app.get("/interventions")
def list_interventions(id_student: Optional[int] = None):
    return {"interventions": _DB.list_interventions(id_student=id_student)}


@app.post("/interventions")
def create_intervention(req: InterventionCreateRequest):
    new_id = _DB.create_intervention(**req.model_dump())
    return {"id": new_id, "status": "Open"}


@app.patch("/interventions/{intervention_id}")
def update_intervention(intervention_id: int, req: InterventionUpdateRequest):
    ok = _DB.update_intervention_progress(intervention_id, **req.model_dump())
    if not ok:
        raise HTTPException(status_code=404, detail="Intervention not found.")
    return {"updated": True, "id": intervention_id}


@app.get("/alerts")
def list_alerts(status: Optional[str] = None, severity: Optional[str] = None):
    return {"alerts": _DB.list_alerts(status=status, severity=severity)}


@app.post("/alerts/sync")
def sync_cohort_alerts(limit: int = 20):
    bundle = _get_bundle()
    df, weekly_df, posts_df = _load_cohort_tables()
    _, probs, enriched = _score_dataframe(df, bundle, weekly_df=weekly_df, posts_df=posts_df)
    enriched["predicted_risk_prob"] = probs
    thresholds = compute_validated_thresholds(enriched["is_at_risk"].values, probs, base_tau=bundle["threshold"])

    flagged = enriched.sort_values("predicted_risk_prob", ascending=False).head(limit)
    created = 0
    for _, row in flagged.iterrows():
        prob = float(row["predicted_risk_prob"])
        sev = classify_risk_tier(prob, thresholds)
        if sev in {"HIGH", "CRITICAL"}:
            inds = detect_warning_indicators(row.to_dict())
            _DB.create_alert(int(row["id_student"]), sev, prob, inds)
            created += 1
    return {"synced_alerts": created, "thresholds": thresholds}


@app.patch("/alerts/{alert_id}")
def update_alert(alert_id: int, req: AlertStatusUpdateRequest):
    ok = _DB.update_alert_status(alert_id, **req.model_dump())
    if not ok:
        raise HTTPException(status_code=404, detail="Alert not found.")
    return {"updated": True, "id": alert_id}


@app.get("/alerts/preferences")
def get_alert_preferences(advisor_id: str = "default_advisor"):
    return _DB.get_preferences(advisor_id)


@app.put("/alerts/preferences")
def save_alert_preferences(req: NotificationPreferenceRequest):
    return _DB.save_preferences(**req.model_dump())
