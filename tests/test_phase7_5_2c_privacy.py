import hashlib
import io
import json
from pathlib import Path

import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.auth import AuthenticatedUser
from src.api.main import app
from src.dashboard.data_service import (
    generate_csv_bytes,
    generate_excel_bytes,
    get_legacy_archive_manifest,
    load_all_datasets,
    load_inference_engine,
    predict_single_with_explanation,
    score_students_live,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sanitized_master_dataset_and_legacy_provenance():
    sanitized_path = Path("data/processed/master_student_features.csv")
    backup_path = Path("data/archive/legacy_v1/master_student_features_legacy_20261126.csv")
    manifest_path = Path("data/archive/legacy_v1/PROVENANCE_MANIFEST.json")

    assert sanitized_path.exists()
    assert backup_path.exists()
    assert manifest_path.exists()

    sanitized_df = pd.read_csv(sanitized_path)
    backup_df = pd.read_csv(backup_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert "latent_risk" not in sanitized_df.columns
    assert "socioacad_risk_prob" not in sanitized_df.columns
    assert sanitized_df.shape == (1200, 38)
    assert backup_df.shape == (1200, 40)

    # Checksums match manifest verbatim
    assert _sha256(backup_path) == manifest["backup_sha256"]
    assert _sha256(sanitized_path) == manifest["sanitized_sha256"]

    # Remaining 38 columns match original values
    pd.testing.assert_frame_equal(
        sanitized_df,
        backup_df.drop(columns=["latent_risk", "socioacad_risk_prob"]),
    )


def test_legacy_archive_access_restricted_to_admin():
    admin = AuthenticatedUser(username="test_admin", role="admin")
    staff = AuthenticatedUser(username="test_staff", role="academic_staff")
    researcher = AuthenticatedUser(username="test_researcher", role="researcher")

    for unauthorized in (None, staff, researcher):
        with pytest.raises(PermissionError):
            get_legacy_archive_manifest(unauthorized)

    manifest = get_legacy_archive_manifest(admin)
    assert manifest["migration_phase"] == "7.5.2C"
    assert set(manifest["dropped_columns"]) == {"latent_risk", "socioacad_risk_prob"}


def test_exports_strip_legacy_risk_fields_and_block_unauthorized_pii():
    admin = AuthenticatedUser(username="test_admin", role="admin")
    researcher = AuthenticatedUser(username="test_researcher", role="researcher")

    df = pd.DataFrame([
        {
            "id_student": 1001,
            "mean_assessment_score": 78.5,
            "latent_risk": 0.42,
            "socioacad_risk_prob": 0.81,
        }
    ])

    # Unauthorized roles cannot export student-level risk/IDs
    with pytest.raises(PermissionError):
        generate_csv_bytes(df, user=researcher, contains_student_pii=True)
    with pytest.raises(PermissionError):
        generate_excel_bytes({"Students": df}, user=None, contains_student_pii=True)

    # Authorized export strips legacy risk columns automatically
    csv_bytes = generate_csv_bytes(df, user=admin, contains_student_pii=True)
    exported_csv = pd.read_csv(io.StringIO(csv_bytes.decode("utf-8")))
    assert "latent_risk" not in exported_csv.columns
    assert "socioacad_risk_prob" not in exported_csv.columns
    assert "id_student" in exported_csv.columns

    xls_bytes = generate_excel_bytes({"Students": df}, user=admin, contains_student_pii=True)
    wb = openpyxl.load_workbook(io.BytesIO(xls_bytes))
    headers = [cell.value for cell in wb["Students"][1]]
    assert "latent_risk" not in headers
    assert "socioacad_risk_prob" not in headers


def test_authorized_prediction_preserved_without_legacy_fields(auth_headers):
    data = load_all_datasets()
    engine = load_inference_engine()
    assert "latent_risk" not in data["master_df"].columns
    assert "socioacad_risk_prob" not in data["master_df"].columns

    sample = data["master_df"].head(3)
    scored = score_students_live(sample, engine, weekly_df=data["weekly_df"], posts_df=data["posts_df"])
    assert "predicted_risk_prob" in scored.columns
    assert "latent_risk" not in scored.columns
    assert "socioacad_risk_prob" not in scored.columns

    single = predict_single_with_explanation(
        sample.iloc[0].to_dict(), engine, weekly_df=data["weekly_df"], posts_df=data["posts_df"]
    )
    assert 0.0 <= single["risk_probability"] <= 1.0

    # API /predict denies researcher and works for academic_staff without legacy fields
    client = TestClient(app)
    row = sample.iloc[0].to_dict()
    row["late_term_spsvi_delta"] = 0.0
    row["sentiment_trend_slope"] = 0.0
    for k, v in list(row.items()):
        if pd.isna(v):
            row[k] = 0.0

    res_denied = client.post("/predict", json=row, headers=auth_headers("researcher"))
    assert res_denied.status_code == 403

    res_ok = client.post("/predict", json=row, headers=auth_headers("academic_staff"))
    assert res_ok.status_code == 200
    body = res_ok.json()
    assert "latent_risk" not in body
    assert "socioacad_risk_prob" not in body
    assert 0.0 <= body["risk_probability"] <= 1.0
