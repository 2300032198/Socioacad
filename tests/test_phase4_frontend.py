import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard.data_service import (
    generate_excel_bytes,
    generate_pdf_bytes,
    load_all_datasets,
    load_inference_engine,
    predict_single_with_explanation,
    score_students_live,
    validate_batch_csv,
)
from src.dashboard.theme import PALETTE


def test_design_system_palette():
    assert PALETTE["bg"] == "#F7F8F6"
    assert PALETTE["white"] == "#FFFFFF"
    assert PALETTE["black"] == "#171717"
    assert PALETTE["green"] == "#239B56"
    assert PALETTE["light_green"] == "#E8F5EC"
    assert PALETTE["orange"] == "#F28C28"
    assert PALETTE["light_orange"] == "#FFF1E3"
    assert PALETTE["grey"] == "#E7E9E8"
    assert PALETTE["secondary"] == "#737873"


def test_data_service_scoring_and_exports():
    data = load_all_datasets()
    engine = load_inference_engine()
    assert not data["master_df"].empty
    assert "latent_risk" not in data["master_df"].columns
    assert engine is not None

    sample = data["master_df"].head(5)
    ok, errs = validate_batch_csv(sample)
    assert ok and not errs

    scored = score_students_live(sample, engine, weekly_df=data["weekly_df"], posts_df=data["posts_df"])
    assert "predicted_risk_prob" in scored.columns
    assert "risk_tier" in scored.columns
    assert len(scored) == 5

    res = predict_single_with_explanation(
        sample.iloc[0].to_dict(), engine, weekly_df=data["weekly_df"], posts_df=data["posts_df"]
    )
    assert 0.0 <= res["risk_probability"] <= 1.0
    assert "top_risk_drivers" in res["explanation"]

    xls = generate_excel_bytes({"Sample": scored})
    assert xls[:2] == b"PK"

    pdf = generate_pdf_bytes("Test Report", "Subtitle", [("Section 1", ["Line 1", "Line 2"])])
    assert pdf[:4] == b"%PDF"


def test_streamlit_app_renders_all_13_sections():
    at = AppTest.from_file("src/dashboard/app.py", default_timeout=30)
    at.run()
    assert not at.exception
    # Unauthenticated visitor sees login gate and zero navigation items
    assert len(at.sidebar.radio) == 0

    at.text_input[0].set_value("test_admin")
    at.text_input[1].set_value("AdminPass!123")
    at.button[0].click().run()
    assert not at.exception

    nav_options = at.sidebar.radio[0].options
    assert len(nav_options) == 13

    for opt in nav_options:
        at.sidebar.radio[0].set_value(opt).run()
        assert not at.exception, f"Exception on page: {opt}"
