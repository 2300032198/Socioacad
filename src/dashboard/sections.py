import json
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.api.auth import AuthenticatedUser
from src.dashboard.data_service import (
    generate_csv_bytes,
    generate_excel_bytes,
    generate_pdf_bytes,
    predict_single_with_explanation,
    score_students_live,
    validate_batch_csv,
)
from src.dashboard.security import (
    authorize_section,
    filter_authorized_students,
    resolve_authorized_advisor_id,
)
from src.dashboard.theme import PALETTE, apply_chart_theme, render_page_header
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
from src.features.pipeline import LEAKAGE_COLUMNS
from src.features.preprocessor import engineer_multimodal_features


def _get_scored_master(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
) -> pd.DataFrame:
    master_df = data["master_df"]
    if master_df.empty:
        return master_df
    if engine is not None:
        return score_students_live(
            master_df,
            engine,
            threshold_override=threshold,
            weekly_df=data.get("weekly_df"),
            posts_df=data.get("posts_df"),
        )
    df = master_df.copy()
    prob = pd.Series(0.0, index=df.index)
    df["predicted_risk_prob"] = prob
    tau = threshold or 0.50
    df["predicted_at_risk"] = (prob >= tau).astype(int)
    df["risk_tier"] = np.where(prob >= 0.70, "CRITICAL", np.where(prob >= 0.45, "MODERATE", "ON_TRACK"))
    return df


def _require_section_access(
    section_name: str,
    current_user: Optional[AuthenticatedUser] = None,
) -> AuthenticatedUser:
    user = current_user or st.session_state.get("current_user")
    authorize_section(user, section_name)
    return user


def _get_authorized_scored_master(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    user: AuthenticatedUser,
) -> pd.DataFrame:
    scored = _get_scored_master(data, engine, threshold)
    return filter_authorized_students(scored, user)


# ---------------------------------------------------------------------------
# 1. OVERVIEW DASHBOARD
# ---------------------------------------------------------------------------
def render_overview(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    _require_section_access("1. Overview Dashboard", current_user)
    render_page_header(
        "Overview Dashboard",
        "Cohort-wide academic performance, live risk predictions, subject trends, and early-warning alerts.",
    )
    scored_df = _get_scored_master(data, engine, threshold)
    weekly_df = data["weekly_df"]
    comp_df = data["comp_df"]

    if scored_df.empty:
        st.warning("No student dataset found. Run the training pipeline first.")
        return

    total_students = len(scored_df)
    avg_perf = float(scored_df["mean_assessment_score"].mean())
    pass_pct = float((scored_df["predicted_at_risk"] == 0).mean() * 100.0)
    at_risk_cnt = int((scored_df["predicted_at_risk"] == 1).sum())
    high_risk_cnt = int((scored_df["predicted_risk_prob"] >= 0.70).sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Students", f"{total_students:,}")
    c2.metric("Average Performance", f"{avg_perf:.1f} pts")
    c3.metric("Predicted Pass Rate", f"{pass_pct:.1f}%")
    c4.metric("At-Risk Students", f"{at_risk_cnt:,}", f"{at_risk_cnt/total_students*100:.1f}% of cohort")
    c5.metric("High-Risk (Critical)", f"{high_risk_cnt:,}", "Prob >= 70%")

    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Performance Distribution")
        res_counts = scored_df["final_result"].value_counts().reset_index()
        res_counts.columns = ["Outcome", "Count"]
        fig = px.pie(
            res_counts,
            values="Count",
            names="Outcome",
            hole=0.48,
            color="Outcome",
            color_discrete_map={
                "Distinction": PALETTE["green"],
                "Pass": "#4FA876",
                "Fail": PALETTE["orange"],
                "Withdrawn": PALETTE["danger"],
            },
        )
        st.plotly_chart(apply_chart_theme(fig, 330), use_container_width=True)

    with col_r:
        st.subheader("Subject (Module) Performance")
        mod_df = scored_df.groupby("code_module").agg(
            Mean_Score=("mean_assessment_score", "mean"),
            At_Risk_Pct=("predicted_at_risk", lambda s: s.mean() * 100),
        ).reset_index()
        fig_mod = px.bar(
            mod_df,
            x="code_module",
            y="Mean_Score",
            text=mod_df["Mean_Score"].round(1),
            color="At_Risk_Pct",
            color_continuous_scale=[PALETTE["green"], PALETTE["orange"]],
            labels={"code_module": "Module", "Mean_Score": "Mean Assessment Score", "At_Risk_Pct": "At-Risk %"},
        )
        st.plotly_chart(apply_chart_theme(fig_mod, 330), use_container_width=True)

    col_b1, col_b2 = st.columns([3, 2])
    with col_b1:
        st.subheader("Weekly Academic & Engagement Trends")
        if not weekly_df.empty:
            merged_w = weekly_df.merge(scored_df[["id_student", "risk_tier"]], on="id_student", how="left")
            w_agg = merged_w.groupby(["week", "risk_tier"])["vle_clicks"].mean().reset_index()
            fig_trend = px.line(
                w_agg,
                x="week",
                y="vle_clicks",
                color="risk_tier",
                markers=True,
                color_discrete_map={
                    "ON_TRACK": PALETTE["green"],
                    "MODERATE": PALETTE["orange"],
                    "CRITICAL": PALETTE["danger"],
                },
                labels={"week": "Academic Week", "vle_clicks": "Mean Weekly VLE Clicks", "risk_tier": "Risk Tier"},
            )
            st.plotly_chart(apply_chart_theme(fig_trend, 320), use_container_width=True)
        else:
            st.info("Weekly sequence data not available.")

    with col_b2:
        st.subheader("Recent High-Risk Alerts")
        alerts = scored_df.sort_values("predicted_risk_prob", ascending=False).head(6)
        st.dataframe(
            alerts[["id_student", "code_module", "mean_assessment_score", "predicted_risk_prob", "risk_tier"]],
            use_container_width=True,
            hide_index=True,
        )

    if not comp_df.empty:
        st.subheader("Model Performance Summary (Untouched 20% Holdout Test)")
        top3 = comp_df.head(3)[["Model", "Family", "Accuracy", "Recall_AtRisk", "F1_AtRisk", "ROC_AUC", "PR_AUC"]]
        st.dataframe(top3, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 2. STUDENTS (MANAGEMENT & PROFILE)
# ---------------------------------------------------------------------------
def render_students(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    user = _require_section_access("2. Students", current_user)
    render_page_header(
        "Student Management",
        "Search, filter, sort, and inspect all student profiles, assessment history, VLE attendance, and live predictions.",
    )
    scored_df = _get_authorized_scored_master(data, engine, threshold, user)
    assess_df = data["assess_df"]
    weekly_df = data["weekly_df"]

    if scored_df.empty:
        st.info("No student records available.")
        return

    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    search_id = f1.text_input("Search by Student ID", placeholder="e.g. 100042")
    mod_opt = ["All"] + sorted(scored_df["code_module"].dropna().unique().tolist())
    sel_mod = f2.selectbox("Module", mod_opt)
    tier_opt = ["All", "CRITICAL", "MODERATE", "ON_TRACK"]
    sel_tier = f3.selectbox("Risk Tier", tier_opt)
    sort_col = f4.selectbox("Sort By", ["predicted_risk_prob", "mean_assessment_score", "total_vle_clicks", "id_student"])

    filtered = scored_df.copy()
    if search_id.strip():
        filtered = filtered[filtered["id_student"].astype(str).str.contains(search_id.strip())]
    if sel_mod != "All":
        filtered = filtered[filtered["code_module"] == sel_mod]
    if sel_tier != "All":
        filtered = filtered[filtered["risk_tier"] == sel_tier]
    filtered = filtered.sort_values(sort_col, ascending=(sort_col == "id_student")).reset_index(drop=True)

    if filtered.empty:
        st.warning("No students match your current search/filter criteria.")
        return

    page_size = 25
    total_pages = max(1, math.ceil(len(filtered) / page_size))
    p_col1, p_col2 = st.columns([1, 4])
    page = p_col1.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    p_col2.caption(f"Showing {(page-1)*page_size + 1}–{min(page*page_size, len(filtered))} of {len(filtered)} students (Page {page}/{total_pages})")

    page_df = filtered.iloc[(page - 1) * page_size : page * page_size]
    st.dataframe(
        page_df[[
            "id_student", "code_module", "code_presentation", "gender",
            "mean_assessment_score", "total_vle_clicks", "spsvi_score",
            "predicted_risk_prob", "risk_tier", "final_result",
        ]],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Student Profile & Academic History")
    sel_sid = st.selectbox("Inspect Student ID", filtered["id_student"].tolist())
    rec = filtered[filtered["id_student"] == sel_sid].iloc[0]

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Student ID", f"#{int(rec['id_student'])}")
    p2.metric("Module / Credits", f"{rec['code_module']} / {int(rec['studied_credits'])}")
    p3.metric("Predicted Risk Prob", f"{rec['predicted_risk_prob']*100:.1f}%", rec["risk_tier"])
    p4.metric("VLE Attendance Proxy", f"{int(rec['total_vle_clicks'])} clicks", f"Mean {rec['avg_weekly_clicks']:.1f}/wk")

    left, right = st.columns(2)
    with left:
        st.markdown("**Assessment Checkpoints**")
        if not assess_df.empty:
            s_ass = assess_df[assess_df["id_student"] == sel_sid].sort_values("assessment_week")
            if not s_ass.empty:
                st.dataframe(s_ass[["id_assessment", "assessment_week", "date_submitted", "score"]], use_container_width=True, hide_index=True)
            else:
                st.info("No assessment records for this student.")

    with right:
        st.markdown("**12-Week Performance & Engagement Timeline**")
        if not weekly_df.empty:
            s_wk = weekly_df[weekly_df["id_student"] == sel_sid].sort_values("week")
            if not s_wk.empty:
                fig_tl = go.Figure()
                fig_tl.add_trace(go.Scatter(x=s_wk["week"], y=s_wk["vle_clicks"], mode="lines+markers", name="VLE Clicks", line=dict(color=PALETTE["green"], width=2.5)))
                fig_tl.add_trace(go.Scatter(x=s_wk["week"], y=s_wk["assessment_score"], mode="lines+markers", name="Assessment Score", line=dict(color=PALETTE["orange"], width=2.5)))
                st.plotly_chart(apply_chart_theme(fig_tl, 270), use_container_width=True)

    # Individual live prediction & downloadable report
    col_btn1, col_btn2 = st.columns(2)
    if engine is not None:
        res = predict_single_with_explanation(rec.to_dict(), engine, persona=str(rec.get("persona", "Adaptive Profile")), threshold_override=threshold)
        pdf_bytes = generate_pdf_bytes(
            title=f"Student Academic Intelligence Report — #{int(sel_sid)}",
            subtitle=f"Module {rec['code_module']} ({rec['code_presentation']}) | Model {engine['bundle']['version']}",
            sections=[
                ("Risk Assessment", [
                    f"Predicted Risk Probability: {res['risk_probability']*100:.1f}% ({res['risk_tier']})",
                    f"Prediction Confidence: {res['confidence']*100:.1f}% | Threshold: {res['threshold_used']:.2f}",
                    f"Mean Assessment Score: {rec['mean_assessment_score']:.1f} | Total VLE Clicks: {int(rec['total_vle_clicks'])}",
                ]),
                ("Advisory Summary", [res["alert"]["full_narrative"]]),
                ("Disclaimer", [res["explanation"]["disclaimer"]]),
            ],
            user=user,
            contains_student_pii=True,
        )
        col_btn1.download_button("Download Student PDF Report", data=pdf_bytes, file_name=f"student_{int(sel_sid)}_report.pdf", mime="application/pdf")

    xls_bytes = generate_excel_bytes({"Student_Profile": pd.DataFrame([rec])}, user=user, contains_student_pii=True)
    col_btn2.download_button("Download Student Excel", data=xls_bytes, file_name=f"student_{int(sel_sid)}_profile.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ---------------------------------------------------------------------------
# 3. PERFORMANCE PREDICTION
# ---------------------------------------------------------------------------
def render_prediction(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    _require_section_access("3. Performance Prediction", current_user)
    render_page_header(
        "Performance Prediction",
        "Interactive student risk prediction using the calibrated production model with live SHAP explanations.",
    )
    if engine is None:
        st.error("Production model bundle is not loaded. Run `python -m src.ensemble.advanced_trainer` first.")
        return

    with st.form("student_prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        id_student = c1.number_input("Student ID", min_value=1, value=109999, step=1)
        code_module = c2.selectbox("Module", ["AAA", "BBB", "CCC", "DDD"])
        code_presentation = c3.selectbox("Presentation", ["2013J", "2014J"])
        gender = c4.selectbox("Gender", ["M", "F"])

        c5, c6, c7, c8 = st.columns(4)
        highest_education = c5.selectbox("Education", ["Lower Than A Level", "A Level or Equivalent", "HE Qualification", "Post Graduate Qualification"])
        imd_band = c6.selectbox("IMD Band", ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"], index=5)
        age_band = c7.selectbox("Age Band", ["0-35", "35-55", "55<="])
        disability = c8.selectbox("Disability", ["N", "Y"])

        c9, c10, c11, c12 = st.columns(4)
        num_of_prev_attempts = c9.number_input("Prev Attempts", min_value=0, max_value=10, value=0)
        studied_credits = c10.number_input("Studied Credits", min_value=30, max_value=240, value=60, step=30)
        mean_assessment_score = c11.slider("Mean Assessment Score", 0.0, 100.0, 62.0, 0.5)
        min_assessment_score = c12.slider("Min Assessment Score", 0.0, 100.0, 50.0, 0.5)

        c13, c14, c15, c16 = st.columns(4)
        total_vle_clicks = c13.number_input("Total VLE Clicks", min_value=0.0, max_value=5000.0, value=620.0, step=10.0)
        vle_late_night_fraction = c14.slider("VLE Late-Night Fraction", 0.0, 1.0, 0.24, 0.01)
        mean_sentiment = c15.slider("Mean Sentiment", -1.0, 1.0, 0.12, 0.02)
        sentiment_std = c16.slider("Sentiment Volatility (std)", 0.0, 1.0, 0.50, 0.02)

        c17, c18, c19, c20 = st.columns(4)
        posting_frequency = c17.number_input("Posting Frequency", min_value=0, max_value=300, value=45)
        late_night_ratio = c18.slider("Social Late-Night Ratio", 0.0, 1.0, 0.30, 0.01)
        avg_response_latency_hrs = c19.number_input("Avg Response Latency (hrs)", min_value=0.0, max_value=72.0, value=11.0, step=0.5)
        spsvi_score = c20.slider("SPSVI Score", 0.0, 1.0, 0.38, 0.01)

        c21, c22 = st.columns(2)
        sentiment_trend_slope = c21.slider("Weekly Sentiment Trend Slope", -0.5, 0.5, 0.0, 0.01)
        late_term_spsvi_delta = c22.slider("Late-Term SPSVI Delta (W9-12 minus W1-4)", -0.5, 0.5, 0.0, 0.01)

        with st.expander("Additional Behavioral & Network Features (Documented Cohort-Median Defaults)"):
            st.caption("Explicitly exposed secondary features initialized to observed cohort medians; adjust as needed.")
            e1, e2, e3 = st.columns(3)
            avg_submission_date = e1.number_input("Avg Submission Date (days)", min_value=0.0, max_value=120.0, value=56.5, step=0.5)
            vle_click_std = e2.number_input("VLE Weekly Click Std", min_value=0.0, max_value=100.0, value=15.0, step=0.5)
            engagement_diversity = e3.number_input("Engagement Diversity (Entropy)", min_value=0.0, max_value=3.0, value=1.85, step=0.05)

            e4, e5, e6 = st.columns(3)
            negative_post_ratio = e4.slider("Negative Post Ratio", 0.0, 1.0, 0.30, 0.01)
            positive_post_ratio = e5.slider("Positive Post Ratio", 0.0, 1.0, 0.55, 0.01)
            degree_centrality = e6.number_input("Peer Degree Centrality", min_value=0.0, max_value=1.0, value=0.005, step=0.001, format="%.4f")

            e7, e8, e9 = st.columns(3)
            betweenness_centrality = e7.number_input("Betweenness Centrality", min_value=0.0, max_value=1.0, value=0.004, step=0.001, format="%.4f")
            pagerank = e8.number_input("Peer PageRank", min_value=0.0, max_value=1.0, value=0.001, step=0.0005, format="%.4f")
            clustering_coefficient = e9.slider("Clustering Coefficient", 0.0, 1.0, 0.37, 0.01)

        submitted = st.form_submit_button("Run Risk Prediction", type="primary")

    if submitted:
        if min_assessment_score > mean_assessment_score:
            st.error("Validation Error: Minimum assessment score cannot exceed mean assessment score.")
            return
        payload = {
            "id_student": int(id_student),
            "code_module": code_module,
            "code_presentation": code_presentation,
            "gender": gender,
            "highest_education": highest_education,
            "imd_band": imd_band,
            "age_band": age_band,
            "num_of_prev_attempts": int(num_of_prev_attempts),
            "studied_credits": int(studied_credits),
            "disability": disability,
            "mean_assessment_score": float(mean_assessment_score),
            "min_assessment_score": float(min_assessment_score),
            "avg_submission_date": float(avg_submission_date),
            "total_vle_clicks": float(total_vle_clicks),
            "vle_click_std": float(vle_click_std),
            "total_late_night_clicks": float(total_vle_clicks * vle_late_night_fraction),
            "vle_late_night_fraction": float(vle_late_night_fraction),
            "mean_sentiment": float(mean_sentiment),
            "sentiment_std": float(sentiment_std),
            "negative_post_ratio": float(negative_post_ratio),
            "positive_post_ratio": float(positive_post_ratio),
            "posting_frequency": float(posting_frequency),
            "late_night_ratio": float(late_night_ratio),
            "avg_response_latency_hrs": float(avg_response_latency_hrs),
            "engagement_diversity": float(engagement_diversity),
            "degree_centrality": float(degree_centrality),
            "betweenness_centrality": float(betweenness_centrality),
            "pagerank": float(pagerank),
            "clustering_coefficient": float(clustering_coefficient),
            "spsvi_score": float(spsvi_score),
            "sentiment_trend_slope": float(sentiment_trend_slope),
            "late_term_spsvi_delta": float(late_term_spsvi_delta),
        }
        with st.spinner("Computing calibrated risk probability and SHAP explanations..."):
            res = predict_single_with_explanation(payload, engine, threshold_override=threshold)

        st.success("Prediction completed successfully.")
        m1, m2, m3, m4 = st.columns(4)
        outcome_txt = "At-Risk (Intervention Needed)" if res["predicted_at_risk"] == 1 else "On Track (Pass Likely)"
        m1.metric("Predicted Outcome", outcome_txt)
        m2.metric("At-Risk Probability", f"{res['risk_probability']*100:.1f}%")
        m3.metric("Risk Tier", res["risk_tier"])
        m4.metric("Prediction Confidence", f"{res['confidence']*100:.1f}%")

        # Probability distribution & SHAP bar chart
        p_col, s_col = st.columns(2)
        with p_col:
            st.subheader("Outcome Probability Distribution")
            prob_df = pd.DataFrame({
                "Outcome": ["Pass / On-Track", "At-Risk (Fail / Withdrawn)"],
                "Probability": [1.0 - res["risk_probability"], res["risk_probability"]],
            })
            fig_p = px.bar(
                prob_df,
                x="Outcome",
                y="Probability",
                color="Outcome",
                color_discrete_map={"Pass / On-Track": PALETTE["green"], "At-Risk (Fail / Withdrawn)": PALETTE["orange"]},
                range_y=[0, 1],
            )
            st.plotly_chart(apply_chart_theme(fig_p, 300), use_container_width=True)

        with s_col:
            st.subheader("Local SHAP Feature Contributions")
            drivers = res["explanation"]["top_risk_drivers"] + res["explanation"]["top_protective_factors"]
            if drivers:
                df_sh = pd.DataFrame(drivers).sort_values("shap_impact")
                df_sh["Direction"] = np.where(df_sh["shap_impact"] > 0, "Risk-Increasing", "Protective")
                fig_sh = px.bar(
                    df_sh,
                    x="shap_impact",
                    y="feature",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={"Risk-Increasing": PALETTE["orange"], "Protective": PALETTE["green"]},
                )
                st.plotly_chart(apply_chart_theme(fig_sh, 300), use_container_width=True)

        box_cls = "alert-box-critical" if res["risk_tier"] == "CRITICAL" else ("alert-box-moderate" if res["risk_tier"] == "MODERATE" else "alert-box-safe")
        st.markdown(f'<div class="{box_cls}"><b>Personalized Advisory Recommendation:</b><br/>{res["alert"]["full_narrative"]}</div>', unsafe_allow_html=True)
        st.caption(res["explanation"]["disclaimer"])


# ---------------------------------------------------------------------------
# 4. BATCH PREDICTION
# ---------------------------------------------------------------------------
def render_batch_prediction(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    user = _require_section_access("4. Batch Prediction", current_user)
    render_page_header(
        "Batch Prediction",
        "Upload a student CSV cohort, validate columns and ranges, run live batch inference, and export results.",
    )
    if engine is None:
        st.error("Production model bundle unavailable.")
        return

    sample_df = data["master_df"].head(10).drop(columns=["is_at_risk", "final_result", "socioacad_risk_prob"], errors="ignore")
    st.download_button(
        "Download Sample Batch CSV Template",
        data=generate_csv_bytes(sample_df, user=user, contains_student_pii=False),
        file_name="batch_prediction_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Cohort CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file to preview records, validate schema, and run batch predictions.")
        return

    try:
        up_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not parse CSV file: {exc}")
        return

    if len(up_df) > 500:
        st.error("Batch upload exceeds the maximum limit of 500 student rows per request.")
        return

    st.subheader("Data Preview")
    st.dataframe(up_df.head(10), use_container_width=True, hide_index=True)

    is_valid, errors = validate_batch_csv(up_df)
    if not is_valid:
        for err in errors:
            st.error(err)
        return

    if st.button("Execute Batch Prediction", type="primary"):
        with st.spinner("Scoring cohort..."):
            scored = score_students_live(up_df, engine, threshold_override=threshold)
        st.success(f"Batch prediction complete for {len(scored)} students.")

        k1, k2, k3 = st.columns(3)
        k1.metric("Students Scored", f"{len(scored):,}")
        k2.metric("Predicted At-Risk", f"{int(scored['predicted_at_risk'].sum()):,}")
        k3.metric("Critical Tier", f"{int((scored['risk_tier'] == 'CRITICAL').sum()):,}")

        tier_counts = scored["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["Risk Tier", "Count"]
        fig_b = px.bar(
            tier_counts,
            x="Risk Tier",
            y="Count",
            color="Risk Tier",
            color_discrete_map={"ON_TRACK": PALETTE["green"], "MODERATE": PALETTE["orange"], "CRITICAL": PALETTE["danger"]},
        )
        st.plotly_chart(apply_chart_theme(fig_b, 280), use_container_width=True)

        d1, d2 = st.columns(2)
        d1.download_button("Download Results (CSV)", data=generate_csv_bytes(scored, user=user, contains_student_pii=True), file_name="batch_predictions.csv", mime="text/csv")
        d2.download_button("Download Results (Excel)", data=generate_excel_bytes({"Batch_Predictions": scored}, user=user, contains_student_pii=True), file_name="batch_predictions.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ---------------------------------------------------------------------------
# 5. RISK ANALYSIS
# ---------------------------------------------------------------------------
def render_risk_analysis(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    user = _require_section_access("5. Risk Analysis", current_user)
    render_page_header(
        "Risk Analysis",
        "Cohort risk distribution, high-risk student table, risk-factor associations, and individual drill-down.",
    )
    scored_df = _get_authorized_scored_master(data, engine, threshold, user)
    if scored_df.empty:
        st.info("No data available.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Risk Tier Distribution")
        tc = scored_df["risk_tier"].value_counts().reset_index()
        tc.columns = ["Tier", "Students"]
        fig = px.pie(tc, values="Students", names="Tier", hole=0.45, color="Tier", color_discrete_map={"ON_TRACK": PALETTE["green"], "MODERATE": PALETTE["orange"], "CRITICAL": PALETTE["danger"]})
        st.plotly_chart(apply_chart_theme(fig, 310), use_container_width=True)

    with c2:
        st.subheader("SPSVI vs Mean Assessment Score")
        fig_sc = px.scatter(
            scored_df,
            x="mean_assessment_score",
            y="spsvi_score",
            color="risk_tier",
            hover_data=["id_student", "code_module", "predicted_risk_prob"],
            color_discrete_map={"ON_TRACK": PALETTE["green"], "MODERATE": PALETTE["orange"], "CRITICAL": PALETTE["danger"]},
        )
        st.plotly_chart(apply_chart_theme(fig_sc, 310), use_container_width=True)

    st.subheader("High-Risk Student Table")
    min_prob = st.slider("Minimum Risk Probability Filter", 0.0, 1.0, 0.50, 0.05)
    hr = scored_df[scored_df["predicted_risk_prob"] >= min_prob].sort_values("predicted_risk_prob", ascending=False)
    st.dataframe(
        hr[["id_student", "code_module", "persona", "mean_assessment_score", "total_vle_clicks", "spsvi_score", "predicted_risk_prob", "risk_tier"]],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Subgroup Fairness & Privacy Audit")
    tau = threshold or (engine["bundle"]["threshold"] if engine else 0.27)
    fairness = evaluate_subgroup_fairness(scored_df, threshold=tau)
    st.caption(fairness["privacy_and_fairness_notice"])
    attr_keys = list(fairness["subgroups"].keys())
    if attr_keys:
        sel_attr = st.selectbox("Audit Subgroup Attribute", attr_keys)
        st.dataframe(pd.DataFrame(fairness["subgroups"][sel_attr]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 6. EARLY WARNING CENTER (4-TIER RISK, ALERTS, INTERVENTIONS & PREFERENCES)
# ---------------------------------------------------------------------------
def render_early_warning(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    user = _require_section_access("6. Early Warning Center", current_user)
    render_page_header(
        "Early Warning Center",
        "Validated 4-tier risk engine, SQLite-backed alert management, teacher interventions, and notification preferences.",
    )
    scored_df = _get_authorized_scored_master(data, engine, threshold, user)
    attn_df = data["attn_df"]
    if scored_df.empty:
        return

    db = SupportDatabase()
    enriched = engineer_multimodal_features(scored_df)
    tau = threshold or (engine["bundle"]["threshold"] if engine else 0.27)
    val_thresh = compute_validated_thresholds(enriched["is_at_risk"].values, enriched["predicted_risk_prob"].values, base_tau=tau)
    enriched["tier_4"] = [classify_risk_tier(float(p), val_thresh) for p in enriched["predicted_risk_prob"]]

    st.info(
        f"Data-Validated 4-Tier Thresholds ({val_thresh['validation_method']}): "
        f"**LOW** < `{val_thresh['low_max']}` | **MODERATE** < `{val_thresh['moderate_max']}` | "
        f"**HIGH** < `{val_thresh['high_max']}` | **CRITICAL** >= `{val_thresh['high_max']}`"
    )

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Low Risk", int((enriched["tier_4"] == "LOW").sum()))
    t2.metric("Moderate Risk", int((enriched["tier_4"] == "MODERATE").sum()))
    t3.metric("High Risk", int((enriched["tier_4"] == "HIGH").sum()))
    t4.metric("Critical Risk", int((enriched["tier_4"] == "CRITICAL").sum()))

    if not attn_df.empty:
        st.subheader("TEA-GRU Weekly Attention Inflection Weights")
        attn_cols = [c for c in attn_df.columns if c.startswith("attn_week_")]
        avg_attn = attn_df[attn_cols].mean().values
        fig_a = go.Figure(data=go.Bar(x=[f"Week {i+1}" for i in range(len(avg_attn))], y=avg_attn, marker_color=PALETTE["green"]))
        st.plotly_chart(apply_chart_theme(fig_a, 240), use_container_width=True)

    tab_alerts, tab_int, tab_prefs = st.tabs(["Alert Management", "Teacher Interventions", "Notification Preferences"])

    with tab_alerts:
        if user.role == "admin":
            if st.button("Sync Top High/Critical Cohort Alerts to Database", type="primary"):
                top_flagged = enriched[enriched["tier_4"].isin(["HIGH", "CRITICAL"])].sort_values("predicted_risk_prob", ascending=False).head(15)
                for _, r in top_flagged.iterrows():
                    inds = detect_warning_indicators(r.to_dict())
                    db.create_alert(
                        int(r["id_student"]),
                        str(r["tier_4"]),
                        float(r["predicted_risk_prob"]),
                        inds,
                        actor=user,
                        sync_mode=True,
                    )
                st.success(f"Synced {len(top_flagged)} High/Critical alerts.")

        alerts = db.list_alerts(actor=user)
        if alerts:
            st.dataframe(
                pd.DataFrame([{
                    "ID": a["id"],
                    "Student": a["id_student"],
                    "Severity": a["severity"],
                    "Risk Prob": round(a["risk_probability"], 4),
                    "Status": a["status"],
                    "Indicators": len(a["indicators"]),
                    "Acknowledged By": a["acknowledged_by"] or "—",
                } for a in alerts]),
                use_container_width=True,
                hide_index=True,
            )
            a_id = st.selectbox("Select Alert ID to Update", [a["id"] for a in alerts])
            c_a1, c_a2, c_a3 = st.columns(3)
            new_status = c_a1.selectbox("New Status", ["Acknowledged", "Resolved"])
            ack_by = c_a2.text_input("Advisor Name", value="Academic Advisor")
            res_note = c_a3.text_input("Resolution Note", placeholder="Contacted student")
            if st.button("Update Alert Status"):
                db.update_alert_status(int(a_id), new_status, ack_by, res_note or None, actor=user)
                st.success(f"Alert #{a_id} updated to {new_status}.")
        else:
            st.info("No alerts in database yet. Click 'Sync Top High/Critical Cohort Alerts' to populate.")

    with tab_int:
        queue = enriched[enriched["tier_4"].isin(["CRITICAL", "HIGH", "MODERATE"])].sort_values("predicted_risk_prob", ascending=False)
        sel_sid = st.selectbox("Select Student for Intervention", queue["id_student"].tolist())
        s_row = queue[queue["id_student"] == sel_sid].iloc[0]
        inds = detect_warning_indicators(s_row.to_dict())
        recs = generate_evidence_recommendations(s_row.to_dict(), inds, str(s_row["tier_4"]))
        default_actions = "; ".join([r["action"] for r in recs[:2]])

        with st.form("intervention_form"):
            teacher = st.text_input("Teacher / Advisor Name", value="Dr. Advisor")
            note = st.text_area("Intervention Note", placeholder="Discussed recent assessment trend and study schedule.")
            actions = st.text_input("Recommended Actions", value=default_actions)
            f_date = st.text_input("Follow-up Date (YYYY-MM-DD)", value="2026-12-03")
            if st.form_submit_button("Create Intervention Record", type="primary"):
                if note.strip():
                    db.create_intervention(
                        id_student=int(sel_sid),
                        teacher_name=teacher,
                        intervention_note=note.strip(),
                        recommended_actions=actions,
                        follow_up_date=f_date,
                        baseline_score=float(s_row["mean_assessment_score"]),
                        baseline_risk_prob=float(s_row["predicted_risk_prob"]),
                        actor=user,
                    )
                    st.success(f"Intervention created for Student #{int(sel_sid)}.")
                else:
                    st.warning("Please enter an intervention note.")

        interventions = db.list_interventions(actor=user)
        if interventions:
            st.subheader("Intervention Records & Before/After Progress")
            int_df = pd.DataFrame(interventions)
            st.dataframe(int_df[["id", "id_student", "teacher_name", "status", "follow_up_date", "baseline_score", "followup_score", "baseline_risk_prob", "followup_risk_prob"]], use_container_width=True, hide_index=True)

            upd_id = st.selectbox("Update Progress for Intervention ID", [i["id"] for i in interventions])
            u1, u2, u3 = st.columns(3)
            u_status = u1.selectbox("Progress Status", ["In Progress", "Completed", "Open"])
            u_score = u2.number_input("Follow-up Score", 0.0, 100.0, 68.0)
            u_risk = u3.number_input("Follow-up Risk Prob", 0.0, 1.0, 0.25)
            if st.button("Save Progress Update"):
                db.update_intervention_progress(int(upd_id), status=u_status, followup_score=u_score, followup_risk_prob=u_risk, actor=user)
                st.success(f"Updated Intervention #{upd_id}.")

    with tab_prefs:
        adv_id = resolve_authorized_advisor_id(user)
        prefs = db.get_preferences(adv_id, actor=user)
        email_en = st.checkbox("Enable Email Digest Alerts", value=prefs["email_enabled"])
        min_sev = st.selectbox("Minimum Alert Severity", ["LOW", "MODERATE", "HIGH", "CRITICAL"], index=["LOW", "MODERATE", "HIGH", "CRITICAL"].index(prefs["min_severity"]))
        freq = st.selectbox("Digest Frequency", ["realtime", "daily", "weekly"], index=["realtime", "daily", "weekly"].index(prefs["digest_frequency"]))
        if st.button("Save Notification Preferences"):
            db.save_preferences(adv_id, email_en, min_sev, freq, actor=user)
            st.success("Notification preferences saved to database.")


# ---------------------------------------------------------------------------
# 7. AI RECOMMENDATIONS
# ---------------------------------------------------------------------------
def render_ai_recommendations(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    user = _require_section_access("7. AI Recommendations", current_user)
    render_page_header(
        "AI Recommendations",
        "Evidence-linked academic recommendations, warning indicator diagnostics, and model uncertainty.",
    )
    scored_df = _get_authorized_scored_master(data, engine, threshold, user)
    if scored_df.empty or engine is None:
        st.info("Load dataset and production bundle to generate personalized recommendations.")
        return

    enriched = engineer_multimodal_features(scored_df)
    tau = threshold or engine["bundle"]["threshold"]
    val_thresh = compute_validated_thresholds(enriched["is_at_risk"].values, enriched["predicted_risk_prob"].values, base_tau=tau)

    sel_sid = st.selectbox("Select Student for Personalized Playbook", enriched.sort_values("predicted_risk_prob", ascending=False)["id_student"].tolist())
    rec = enriched[enriched["id_student"] == sel_sid].iloc[0]
    prob = float(rec["predicted_risk_prob"])
    tier = classify_risk_tier(prob, val_thresh)
    unc = compute_prediction_uncertainty(prob, tau)
    inds = detect_warning_indicators(rec.to_dict())
    recs = generate_evidence_recommendations(rec.to_dict(), inds, tier)

    c1, c2, c3 = st.columns(3)
    c1.metric("Validated Risk Tier", tier, f"{prob*100:.1f}% prob")
    c2.metric("Uncertainty", unc["uncertainty_level"], f"Entropy={unc['binary_entropy']}")
    c3.metric("Active Indicators", len(inds))
    st.caption(unc["note"])

    st.subheader("Detected Warning Indicators")
    if inds:
        st.dataframe(pd.DataFrame(inds), use_container_width=True, hide_index=True)
    else:
        st.success("No adverse warning indicators triggered for this student.")

    st.subheader("Evidence-Linked Recommendations")
    for r in recs:
        st.markdown(f'<div class="acad-card"><b>{r["category"]}</b><br/>{r["action"]}<br/><small style="color:{PALETTE["secondary"]}">Evidence: {r["evidence"]}</small></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 8. ACADEMIC ANALYTICS
# ---------------------------------------------------------------------------
def render_academic_analytics(
    data: Dict[str, Any],
    current_user: Optional[AuthenticatedUser] = None,
):
    _require_section_access("8. Academic Analytics", current_user)
    render_page_header(
        "Academic Analytics",
        "Deep-dive analytics across modules, Digital Behaviour Personas, and demographic subgroups.",
    )
    df = data["master_df"]
    if df.empty:
        return

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Assessment Scores by Module & Outcome")
        fig_box = px.box(
            df,
            x="code_module",
            y="mean_assessment_score",
            color="final_result",
            color_discrete_map={"Distinction": PALETTE["green"], "Pass": "#4FA876", "Fail": PALETTE["orange"], "Withdrawn": PALETTE["danger"]},
        )
        st.plotly_chart(apply_chart_theme(fig_box, 340), use_container_width=True)

    with c2:
        st.subheader("At-Risk Rate by Persona Archetype")
        if "persona" in df.columns:
            p_agg = df.groupby("persona")["is_at_risk"].agg(["count", "mean"]).reset_index()
            p_agg["At_Risk_Pct"] = p_agg["mean"] * 100
            fig_p = px.bar(p_agg, x="persona", y="At_Risk_Pct", text=p_agg["At_Risk_Pct"].round(1), color="At_Risk_Pct", color_continuous_scale=[PALETTE["green"], PALETTE["orange"]])
            st.plotly_chart(apply_chart_theme(fig_p, 340), use_container_width=True)

    st.subheader("Demographic Subgroup Breakdown")
    grp_col = st.selectbox("Group By Demographic Attribute", ["gender", "age_band", "highest_education", "disability", "imd_band"])
    sub_df = df.groupby(grp_col).agg(Students=("id_student", "count"), Mean_Score=("mean_assessment_score", "mean"), At_Risk_Rate=("is_at_risk", lambda s: s.mean() * 100)).reset_index()
    st.dataframe(sub_df.round(2), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 9. MODEL LABORATORY
# ---------------------------------------------------------------------------
def render_model_laboratory(
    data: Dict[str, Any],
    current_user: Optional[AuthenticatedUser] = None,
):
    _require_section_access("9. Model Laboratory", current_user)
    render_page_header(
        "Model Laboratory",
        "Controlled comparison of all 22 ML, Deep Learning, and Ensemble models across 5-Fold CV (Dev) and Untouched 20% Holdout Test.",
    )
    comp_df = data["comp_df"]
    cls_reports = data["cls_reports"]
    reg_df = data["reg_df"]

    if comp_df.empty:
        st.warning("No model comparison results found. Run `python -m src.ensemble.advanced_trainer` first.")
        return

    st.info("Evaluation Hygiene: `CV_Accuracy` and `CV_AtRisk_F1` are measured on 5-Fold Stratified CV within the 80% dev set (`n=960`). All other columns are measured ONCE on the untouched 20% holdout test set (`n=240`).")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    metric_choice = st.selectbox("Compare Metric Across Models", ["F1_AtRisk", "Recall_AtRisk", "Precision_AtRisk", "ROC_AUC", "PR_AUC", "Accuracy", "Balanced_Accuracy"])
    fig_m = px.bar(
        comp_df.sort_values(metric_choice, ascending=True),
        x=metric_choice,
        y="Model",
        orientation="h",
        color="Family",
        color_discrete_map={"ML": PALETTE["green"], "ML+SMOTE": "#737873", "DL-Tabular": "#5D6D7E", "DL-Sequence": PALETTE["orange"], "Ensemble": "#1E8449"},
    )
    st.plotly_chart(apply_chart_theme(fig_m, 560), use_container_width=True)

    if cls_reports:
        st.subheader("Confusion Matrix & Classification Report (Holdout Test)")
        sel_model = st.selectbox("Select Model", comp_df["Model"].tolist())
        row_m = comp_df[comp_df["Model"] == sel_model].iloc[0]
        cm = json.loads(row_m["Confusion_Matrix"])
        c1, c2 = st.columns([1, 2])
        with c1:
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred Not At-Risk", "Pred At-Risk"],
                y=["True Not At-Risk", "True At-Risk"],
                color_continuous_scale=[[0, PALETTE["light_green"]], [1, PALETTE["green"]]],
            )
            st.plotly_chart(apply_chart_theme(fig_cm, 300), use_container_width=True)
        with c2:
            if sel_model in cls_reports:
                st.dataframe(pd.DataFrame(cls_reports[sel_model]).T.round(4), use_container_width=True)

    if not reg_df.empty:
        st.subheader("Experiment Tracking History")
        st.dataframe(reg_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 10. MODEL EXPLAINABILITY
# ---------------------------------------------------------------------------
def render_explainability(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    _require_section_access("10. Model Explainability", current_user)
    render_page_header(
        "Model Explainability (SHAP)",
        "Global feature importance and individual student SHAP attributions. Values reflect statistical associations, not proven causation.",
    )
    shap_df = data["shap_df"]
    if not shap_df.empty:
        st.subheader("Global SHAP Feature Importance (Top 20)")
        top_sh = shap_df.head(20).iloc[::-1]
        top_sh["Direction"] = np.where(top_sh["mean_signed_shap"] > 0, "Avg Risk-Increasing", "Avg Protective")
        fig_g = px.bar(
            top_sh,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            color="Direction",
            color_discrete_map={"Avg Risk-Increasing": PALETTE["orange"], "Avg Protective": PALETTE["green"]},
        )
        st.plotly_chart(apply_chart_theme(fig_g, 480), use_container_width=True)

    if engine is not None and not data["master_df"].empty:
        st.subheader("Individual Student SHAP Drill-Down")
        sid = st.selectbox("Select Student ID for SHAP", data["master_df"]["id_student"].tolist())
        rec = data["master_df"][data["master_df"]["id_student"] == sid].iloc[0]
        res = predict_single_with_explanation(
            rec.to_dict(),
            engine,
            threshold_override=threshold,
            weekly_df=data.get("weekly_df"),
            posts_df=data.get("posts_df"),
        )
        drivers = res["explanation"]["top_risk_drivers"] + res["explanation"]["top_protective_factors"]
        if drivers:
            df_d = pd.DataFrame(drivers).sort_values("shap_impact")
            df_d["Impact"] = np.where(df_d["shap_impact"] > 0, "Risk-Increasing", "Protective")
            fig_l = px.bar(df_d, x="shap_impact", y="feature", orientation="h", color="Impact", color_discrete_map={"Risk-Increasing": PALETTE["orange"], "Protective": PALETTE["green"]})
            st.plotly_chart(apply_chart_theme(fig_l, 320), use_container_width=True)


# ---------------------------------------------------------------------------
# 11. REPORTS
# ---------------------------------------------------------------------------
def render_reports(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    threshold: Optional[float],
    current_user: Optional[AuthenticatedUser] = None,
):
    user = _require_section_access("11. Reports", current_user)
    render_page_header(
        "Reports & Exports",
        "Generate and download Individual Student, Class/Module, Performance, Risk, and Model Evaluation reports in PDF and Excel formats.",
    )
    comp_df = data["comp_df"]

    r1, r2 = st.columns(2)
    with r1:
        st.subheader("Cohort & Risk Reports")
        if user.role in {"admin", "academic_staff"}:
            scored_df = _get_authorized_scored_master(data, engine, threshold, user)
            if scored_df.empty:
                st.info("No authorized student records available for cohort export.")
            else:
                risk_only = scored_df[scored_df["predicted_at_risk"] == 1].sort_values("predicted_risk_prob", ascending=False)
                mod_summary = scored_df.groupby("code_module").agg(
                    Students=("id_student", "count"),
                    Mean_Score=("mean_assessment_score", "mean"),
                    At_Risk_Count=("predicted_at_risk", "sum"),
                ).reset_index()

                st.download_button(
                    "Download Risk Report (Excel)",
                    data=generate_excel_bytes(
                        {"At_Risk_Students": risk_only, "Module_Summary": mod_summary},
                        user=user,
                        contains_student_pii=True,
                    ),
                    file_name="academic_risk_report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

                pdf_risk = generate_pdf_bytes(
                    title="SocioAcad-Net Cohort Risk & Performance Report",
                    subtitle=f"Total Students: {len(scored_df)} | Flagged At-Risk: {len(risk_only)}",
                    sections=[
                        ("Cohort Summary", [
                            f"Average Assessment Score: {scored_df['mean_assessment_score'].mean():.2f}",
                            f"Predicted Pass Rate: {(scored_df['predicted_at_risk'] == 0).mean()*100:.1f}%",
                            f"Critical Risk (>=70%): {(scored_df['predicted_risk_prob'] >= 0.70).sum()} students",
                        ]),
                        ("Module Breakdown", [
                            f"Module {r['code_module']}: {int(r['Students'])} students | Mean Score {r['Mean_Score']:.1f} | At-Risk {int(r['At_Risk_Count'])}"
                            for _, r in mod_summary.iterrows()
                        ]),
                    ],
                    user=user,
                    contains_student_pii=True,
                )
                st.download_button("Download Cohort Performance & Risk PDF", data=pdf_risk, file_name="cohort_risk_report.pdf", mime="application/pdf")
        else:
            st.info("Student-level cohort risk exports are restricted to Administrators and Academic Staff.")

    with r2:
        st.subheader("Model Evaluation Reports")
        if not comp_df.empty:
            st.download_button(
                "Download Model Evaluation Report (Excel)",
                data=generate_excel_bytes(
                    {"Model_Comparison": comp_df, "SHAP_Importance": data["shap_df"]},
                    user=user,
                    contains_student_pii=False,
                ),
                file_name="model_evaluation_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            top = comp_df.iloc[0]
            pdf_eval = generate_pdf_bytes(
                title="SocioAcad-Net Model Evaluation Report",
                subtitle="5-Fold Stratified CV (Dev n=960) & Untouched Holdout Test (n=240)",
                sections=[
                    ("Top Performing Model", [
                        f"Model: {top['Model']} ({top['Family']})",
                        f"Holdout Accuracy: {top['Accuracy']} | Balanced Accuracy: {top['Balanced_Accuracy']}",
                        f"At-Risk F1: {top['F1_AtRisk']} | Recall: {top['Recall_AtRisk']} | Precision: {top['Precision_AtRisk']}",
                        f"ROC-AUC: {top['ROC_AUC']} | PR-AUC: {top['PR_AUC']}",
                    ]),
                    ("Top 5 Candidates", [
                        f"{r['Model']}: Acc={r['Accuracy']}, F1_AtRisk={r['F1_AtRisk']}, Recall={r['Recall_AtRisk']}, PR_AUC={r['PR_AUC']}"
                        for _, r in comp_df.head(5).iterrows()
                    ]),
                ],
                user=user,
                contains_student_pii=False,
            )
            st.download_button("Download Model Evaluation PDF", data=pdf_eval, file_name="model_evaluation_report.pdf", mime="application/pdf")


# ---------------------------------------------------------------------------
# 12. DATA MANAGEMENT
# ---------------------------------------------------------------------------
def render_data_management(
    data: Dict[str, Any],
    engine: Optional[Dict[str, Any]],
    current_user: Optional[AuthenticatedUser] = None,
):
    _require_section_access("12. Data Management", current_user)
    render_page_header(
        "Data Management",
        "Dataset inventory, schema validation, missing/duplicate audit, and leakage-guard verification.",
    )
    inventory = []
    for key, label in [
        ("master_df", "Master Student Features"),
        ("weekly_df", "Weekly Sequence Trajectories"),
        ("assess_df", "Raw Student Assessments"),
        ("vle_df", "Raw Student VLE Clickstreams"),
    ]:
        df = data[key]
        inventory.append({
            "Dataset": label,
            "Rows": len(df),
            "Columns": len(df.columns) if not df.empty else 0,
            "Missing_Values": int(df.isnull().sum().sum()) if not df.empty else 0,
            "Leakage_Cols_Present": ", ".join([c for c in ["latent_risk", "socioacad_risk_prob"] if c in df.columns]) or "None (Clean)",
        })
    st.dataframe(pd.DataFrame(inventory), use_container_width=True, hide_index=True)

    if engine is not None:
        st.subheader("Production Bundle Manifest")
        st.json(engine["bundle"]["manifest"])


# ---------------------------------------------------------------------------
# 13. SETTINGS
# ---------------------------------------------------------------------------
def render_settings(
    engine: Optional[Dict[str, Any]],
    current_user: Optional[AuthenticatedUser] = None,
):
    _require_section_access("13. Settings", current_user)
    render_page_header(
        "Settings",
        "Configure decision threshold, inspect active model version, and manage FastAPI endpoint settings.",
    )
    default_tau = engine["bundle"]["threshold"] if engine is not None else 0.50
    tau = st.slider("Advisor Decision Threshold (tau)", 0.15, 0.75, float(st.session_state.get("custom_threshold", default_tau)), 0.01)
    st.session_state["custom_threshold"] = tau
    st.caption(f"Model calibrated optimal threshold from OOF tuning: `{default_tau:.2f}`")

    api_url = st.text_input("FastAPI Backend URL", value=st.session_state.get("api_url", "http://127.0.0.1:8000"))
    st.session_state["api_url"] = api_url
    if st.button("Save Settings", type="primary"):
        st.success("Dashboard settings updated for current session.")
