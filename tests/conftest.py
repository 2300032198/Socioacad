import json
import secrets
import pytest

from src.api.auth import create_access_token, hash_password


@pytest.fixture(autouse=True)
def _configure_test_auth_env(monkeypatch):
    """Configures ephemeral test-only auth env vars for pytest runs."""
    test_secret = "pytest-ephemeral-signing-key-" + secrets.token_hex(16)
    users = {
        "test_admin": {"password_hash": hash_password("AdminPass!123"), "role": "admin"},
        "test_staff": {"password_hash": hash_password("StaffPass!123"), "role": "academic_staff"},
        "test_researcher": {"password_hash": hash_password("ResPass!123"), "role": "researcher"},
    }
    monkeypatch.setenv("SOCIOACAD_JWT_SECRET", test_secret)
    monkeypatch.setenv("SOCIOACAD_USERS_JSON", json.dumps(users))


@pytest.fixture
def auth_headers():
    def _make(role: str = "admin", username: str = None) -> dict:
        uname = username or f"test_{'staff' if role == 'academic_staff' else role}"
        token = create_access_token(uname, role, expires_seconds=3600)
        return {"Authorization": f"Bearer {token}"}
    return _make
