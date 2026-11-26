import streamlit as st

from src.dashboard.data_service import load_all_datasets, load_inference_engine
from src.dashboard.sections import (
    render_academic_analytics,
    render_ai_recommendations,
    render_batch_prediction,
    render_data_management,
    render_early_warning,
    render_explainability,
    render_model_laboratory,
    render_overview,
    render_prediction,
    render_reports,
    render_risk_analysis,
    render_settings,
    render_students,
)
from src.dashboard.theme import inject_design_system

st.set_page_config(
    page_title="SocioAcad-Net | Academic Intelligence Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_design_system()

NAVIGATION_ITEMS = [
    "1. Overview Dashboard",
    "2. Students",
    "3. Performance Prediction",
    "4. Batch Prediction",
    "5. Risk Analysis",
    "6. Early Warning Center",
    "7. AI Recommendations",
    "8. Academic Analytics",
    "9. Model Laboratory",
    "10. Model Explainability",
    "11. Reports",
    "12. Data Management",
    "13. Settings",
]

st.sidebar.markdown("## SocioAcad-Net")
st.sidebar.caption("Academic Intelligence & Early-Warning Platform")
st.sidebar.markdown("---")

selected_page = st.sidebar.radio("Navigation", NAVIGATION_ITEMS)

data = load_all_datasets()
engine = load_inference_engine()
threshold = st.session_state.get("custom_threshold", engine["bundle"]["threshold"] if engine else None)

if engine is not None:
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Active Model: **{engine['bundle']['manifest'].get('best_deployable_model')}**  \n"
        f"Bundle: `{engine['bundle']['version']}` | Threshold: `{threshold:.2f}`"
    )

if selected_page == "1. Overview Dashboard":
    render_overview(data, engine, threshold)
elif selected_page == "2. Students":
    render_students(data, engine, threshold)
elif selected_page == "3. Performance Prediction":
    render_prediction(data, engine, threshold)
elif selected_page == "4. Batch Prediction":
    render_batch_prediction(data, engine, threshold)
elif selected_page == "5. Risk Analysis":
    render_risk_analysis(data, engine, threshold)
elif selected_page == "6. Early Warning Center":
    render_early_warning(data, engine, threshold)
elif selected_page == "7. AI Recommendations":
    render_ai_recommendations(data, engine, threshold)
elif selected_page == "8. Academic Analytics":
    render_academic_analytics(data)
elif selected_page == "9. Model Laboratory":
    render_model_laboratory(data)
elif selected_page == "10. Model Explainability":
    render_explainability(data, engine, threshold)
elif selected_page == "11. Reports":
    render_reports(data, engine, threshold)
elif selected_page == "12. Data Management":
    render_data_management(data, engine)
elif selected_page == "13. Settings":
    render_settings(engine)
