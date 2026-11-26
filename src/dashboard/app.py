import pathlib
import sys

# ---------------------------------------------------------------------------
# Ensure the project root (the directory containing the top-level `src/`
# package) is on sys.path before any `from src.` imports are resolved.
# When launched via `streamlit run src/dashboard/app.py` Streamlit inserts
# only the script's own directory (src/dashboard/) into sys.path, so the
# `src` package is not visible.  This guard adds the project root once and
# is a no-op when the root is already present (e.g. pytest, uvicorn, or a
# PYTHONPATH-aware shell).
# ---------------------------------------------------------------------------
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]  # …/capstone 2
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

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
from src.dashboard.security import (
    DashboardAuthConfigError,
    authenticate_dashboard_user,
    authorize_section,
    check_auth_configuration,
    get_allowed_sections,
    validate_session_token,
)
from src.dashboard.theme import inject_design_system

st.set_page_config(
    page_title="SocioAcad-Net | Academic Intelligence Platform",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_design_system()


def _clear_auth_session() -> None:
    for key in ("auth_token", "auth_user", "auth_role", "advisor_id", "current_user"):
        st.session_state.pop(key, None)


try:
    check_auth_configuration()
except DashboardAuthConfigError as exc:
    st.error(f"Security Configuration Error: {exc}")
    st.stop()

current_user = validate_session_token(st.session_state.get("auth_token"))
if current_user is None:
    _clear_auth_session()
    st.title("SocioAcad-Net | Sign In")
    st.caption("Authorized academic staff, researchers, and administrators only.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", type="primary")
        if submitted:
            try:
                session_data = authenticate_dashboard_user(username.strip(), password)
                st.session_state["auth_token"] = session_data["access_token"]
                st.session_state["auth_user"] = session_data["username"]
                st.session_state["auth_role"] = session_data["role"]
                st.session_state["advisor_id"] = session_data["advisor_id"]
                st.rerun()
            except Exception:
                st.error("Invalid username or password.")
    st.stop()

st.session_state["current_user"] = current_user
allowed_items = get_allowed_sections(current_user.role)
if not allowed_items:
    st.error("Your account has no authorized dashboard sections.")
    st.stop()

requested_page = st.query_params.get("page")
if requested_page and requested_page not in allowed_items:
    st.error(f"Access Denied: Role '{current_user.role}' is not authorized to access '{requested_page}'.")
    st.stop()

st.sidebar.markdown("## SocioAcad-Net")
st.sidebar.caption("Academic Intelligence & Early-Warning Platform")
st.sidebar.info(f"Signed in as **{current_user.username}** (`{current_user.role}`)")
if st.sidebar.button("Logout"):
    _clear_auth_session()
    st.rerun()
st.sidebar.markdown("---")

default_index = allowed_items.index(requested_page) if requested_page in allowed_items else 0
selected_page = st.sidebar.radio("Navigation", allowed_items, index=default_index)

authorize_section(current_user, selected_page)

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
    render_overview(data, engine, threshold, current_user=current_user)
elif selected_page == "2. Students":
    render_students(data, engine, threshold, current_user=current_user)
elif selected_page == "3. Performance Prediction":
    render_prediction(data, engine, threshold, current_user=current_user)
elif selected_page == "4. Batch Prediction":
    render_batch_prediction(data, engine, threshold, current_user=current_user)
elif selected_page == "5. Risk Analysis":
    render_risk_analysis(data, engine, threshold, current_user=current_user)
elif selected_page == "6. Early Warning Center":
    render_early_warning(data, engine, threshold, current_user=current_user)
elif selected_page == "7. AI Recommendations":
    render_ai_recommendations(data, engine, threshold, current_user=current_user)
elif selected_page == "8. Academic Analytics":
    render_academic_analytics(data, current_user=current_user)
elif selected_page == "9. Model Laboratory":
    render_model_laboratory(data, current_user=current_user)
elif selected_page == "10. Model Explainability":
    render_explainability(data, engine, threshold, current_user=current_user)
elif selected_page == "11. Reports":
    render_reports(data, engine, threshold, current_user=current_user)
elif selected_page == "12. Data Management":
    render_data_management(data, engine, current_user=current_user)
elif selected_page == "13. Settings":
    render_settings(engine, current_user=current_user)
