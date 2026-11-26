import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "bg": "#F7F8F6",
    "white": "#FFFFFF",
    "black": "#171717",
    "green": "#239B56",
    "light_green": "#E8F5EC",
    "orange": "#F28C28",
    "light_orange": "#FFF1E3",
    "grey": "#E7E9E8",
    "secondary": "#737873",
    "danger": "#C0392B",
    "light_danger": "#FDEDEC",
}


def inject_design_system():
    """Injects the clean light-theme SaaS CSS design system."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp {{
            background-color: {PALETTE["bg"]} !important;
            color: {PALETTE["black"]} !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        }}

        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["white"]} !important;
            border-right: 1px solid {PALETTE["grey"]} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {PALETTE["black"]} !important;
        }}

        /* Metric cards */
        div[data-testid="stMetric"] {{
            background-color: {PALETTE["white"]};
            border: 1px solid {PALETTE["grey"]};
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(23, 23, 23, 0.05);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        div[data-testid="stMetric"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(23, 23, 23, 0.08);
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {PALETTE["secondary"]} !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        div[data-testid="stMetricValue"] {{
            color: {PALETTE["black"]} !important;
            font-weight: 700 !important;
        }}

        /* Cards & Containers */
        .acad-card {{
            background-color: {PALETTE["white"]};
            border: 1px solid {PALETTE["grey"]};
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 1px 3px rgba(23, 23, 23, 0.05);
            margin-bottom: 16px;
        }}
        .acad-header {{
            background-color: {PALETTE["white"]};
            border: 1px solid {PALETTE["grey"]};
            border-left: 4px solid {PALETTE["green"]};
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 20px;
            box-shadow: 0 1px 3px rgba(23, 23, 23, 0.04);
        }}
        .acad-header h1 {{
            margin: 0 0 4px 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: {PALETTE["black"]};
        }}
        .acad-header p {{
            margin: 0;
            color: {PALETTE["secondary"]};
            font-size: 0.94rem;
        }}

        /* Status Badges & Alert Boxes */
        .badge-green {{
            display: inline-block;
            background: {PALETTE["light_green"]};
            color: {PALETTE["green"]};
            border: 1px solid {PALETTE["green"]}33;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .badge-orange {{
            display: inline-block;
            background: {PALETTE["light_orange"]};
            color: {PALETTE["orange"]};
            border: 1px solid {PALETTE["orange"]}44;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .badge-critical {{
            display: inline-block;
            background: {PALETTE["light_danger"]};
            color: {PALETTE["danger"]};
            border: 1px solid {PALETTE["danger"]}44;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}

        .alert-box-critical {{
            background-color: {PALETTE["light_danger"]};
            border-left: 4px solid {PALETTE["danger"]};
            padding: 14px 16px;
            border-radius: 8px;
            color: {PALETTE["black"]};
            margin-bottom: 12px;
        }}
        .alert-box-moderate {{
            background-color: {PALETTE["light_orange"]};
            border-left: 4px solid {PALETTE["orange"]};
            padding: 14px 16px;
            border-radius: 8px;
            color: {PALETTE["black"]};
            margin-bottom: 12px;
        }}
        .alert-box-safe {{
            background-color: {PALETTE["light_green"]};
            border-left: 4px solid {PALETTE["green"]};
            padding: 14px 16px;
            border-radius: 8px;
            color: {PALETTE["black"]};
            margin-bottom: 12px;
        }}

        /* Buttons */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 8px !important;
            border: 1px solid {PALETTE["grey"]} !important;
            font-weight: 600 !important;
            transition: all 0.15s ease !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: {PALETTE["green"]} !important;
            color: {PALETTE["white"]} !important;
            border-color: {PALETTE["green"]} !important;
        }}

        /* Responsive adjustments */
        @media (max-width: 768px) {{
            .acad-header h1 {{ font-size: 1.25rem; }}
            div[data-testid="stMetric"] {{ padding: 12px; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="acad-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_chart_theme(fig: go.Figure, height: int = 360) -> go.Figure:
    """Applies clean light-theme styling to all Plotly figures."""
    fig.update_layout(
        paper_bgcolor=PALETTE["white"],
        plot_bgcolor=PALETTE["white"],
        font=dict(color=PALETTE["black"], family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=30, r=20, t=45, b=35),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor=PALETTE["grey"], borderwidth=1),
        xaxis=dict(gridcolor=PALETTE["grey"], zerolinecolor=PALETTE["grey"]),
        yaxis=dict(gridcolor=PALETTE["grey"], zerolinecolor=PALETTE["grey"]),
    )
    return fig
