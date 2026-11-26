import json
import logging
import os
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from src.api.auth import (
    AuthenticatedUser,
    VALID_ROLES,
    authenticate_credentials,
    create_access_token,
    decode_access_token,
    get_jwt_secret,
    load_user_store,
)

security_logger = logging.getLogger("socioacad.security")

ALL_NAVIGATION_ITEMS: List[str] = [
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

SECTION_PERMISSIONS: Dict[str, Set[str]] = {
    "1. Overview Dashboard": {"admin", "academic_staff", "researcher"},
    "2. Students": {"admin", "academic_staff"},
    "3. Performance Prediction": {"admin", "academic_staff"},
    "4. Batch Prediction": {"admin", "academic_staff"},
    "5. Risk Analysis": {"admin", "academic_staff"},
    "6. Early Warning Center": {"admin", "academic_staff"},
    "7. AI Recommendations": {"admin", "academic_staff"},
    "8. Academic Analytics": {"admin", "academic_staff", "researcher"},
    "9. Model Laboratory": {"admin", "academic_staff", "researcher"},
    "10. Model Explainability": {"admin", "academic_staff", "researcher"},
    "11. Reports": {"admin", "academic_staff", "researcher"},
    "12. Data Management": {"admin"},
    "13. Settings": {"admin"},
}

STUDENT_PII_SECTIONS: Set[str] = {
    "2. Students",
    "3. Performance Prediction",
    "4. Batch Prediction",
    "5. Risk Analysis",
    "6. Early Warning Center",
    "7. AI Recommendations",
}


class DashboardAuthConfigError(RuntimeError):
    """Raised when required dashboard authentication configuration is missing or invalid."""


def check_auth_configuration() -> None:
    """Fails closed if JWT secret or user store configuration is missing/invalid."""
    try:
        get_jwt_secret()
        load_user_store()
    except Exception as exc:
        raise DashboardAuthConfigError(
            "Dashboard authentication configuration is missing or invalid. "
            "Set SOCIOACAD_JWT_SECRET and SOCIOACAD_USERS_JSON."
        ) from exc


def _get_user_metadata(username: str) -> Dict[str, Any]:
    raw = os.environ.get("SOCIOACAD_USERS_JSON", "")
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        record = parsed.get(username, {})
        return record if isinstance(record, dict) else {}
    except Exception:
        return {}


def authenticate_dashboard_user(username: str, password: str) -> Dict[str, Any]:
    """Authenticates a dashboard user against the shared user store and issues a session JWT."""
    check_auth_configuration()
    user = authenticate_credentials(username, password)
    ttl = int(os.environ.get("SOCIOACAD_TOKEN_TTL_SECONDS", "3600"))
    token = create_access_token(user.username, user.role, expires_seconds=ttl)
    meta = _get_user_metadata(user.username)
    advisor_id = str(meta.get("advisor_id") or user.username)
    security_logger.info("dashboard_login_success user=%s role=%s", user.username, user.role)
    return {
        "access_token": token,
        "username": user.username,
        "role": user.role,
        "advisor_id": advisor_id,
        "assigned_students": meta.get("assigned_students"),
        "assigned_modules": meta.get("assigned_modules"),
    }


def validate_session_token(token: Optional[str]) -> Optional[AuthenticatedUser]:
    """Validates a stored session JWT; returns None if missing, expired, or invalid."""
    if not token:
        return None
    check_auth_configuration()
    try:
        return decode_access_token(token)
    except Exception:
        return None


def get_allowed_sections(role: str) -> List[str]:
    """Returns ordered navigation items permitted for the given role."""
    if role not in VALID_ROLES:
        return []
    return [item for item in ALL_NAVIGATION_ITEMS if role in SECTION_PERMISSIONS.get(item, set())]


def authorize_section(user: Optional[AuthenticatedUser], section_name: str) -> None:
    """Enforces server-side RBAC for a dashboard section; raises PermissionError on denial."""
    if user is None:
        raise PermissionError("Authentication is required to access dashboard sections.")
    allowed = SECTION_PERMISSIONS.get(section_name)
    if allowed is None or user.role not in allowed:
        security_logger.warning(
            "dashboard_section_denied user=%s role=%s section=%s",
            user.username,
            user.role,
            section_name,
        )
        raise PermissionError(f"Role '{user.role}' is not authorized to access '{section_name}'.")


def authorize_roles(user: Optional[AuthenticatedUser], allowed_roles: Set[str], action: str = "operation") -> None:
    """Enforces role-based authorization for a data-access or export operation."""
    if user is None:
        raise PermissionError(f"Authentication is required for {action}.")
    if user.role not in allowed_roles:
        security_logger.warning(
            "dashboard_operation_denied user=%s role=%s action=%s",
            user.username,
            user.role,
            action,
        )
        raise PermissionError(f"Role '{user.role}' is not authorized for {action}.")


def resolve_authorized_advisor_id(user: Optional[AuthenticatedUser], requested_advisor_id: Optional[str] = None) -> str:
    """Resolves and enforces advisor ownership for preference/alert operations."""
    if user is None:
        raise PermissionError("Authentication is required.")
    if user.role not in {"admin", "academic_staff"}:
        raise PermissionError(f"Role '{user.role}' is not authorized for advisor operations.")
    meta = _get_user_metadata(user.username)
    own_advisor_id = str(meta.get("advisor_id") or user.username)
    target = requested_advisor_id or own_advisor_id
    if user.role == "academic_staff" and target != own_advisor_id:
        security_logger.warning(
            "advisor_isolation_violation user=%s requested_advisor=%s",
            user.username,
            target,
        )
        raise PermissionError("Academic staff cannot access or modify another advisor's records.")
    return target


def filter_authorized_students(df: pd.DataFrame, user: Optional[AuthenticatedUser]) -> pd.DataFrame:
    """Filters student-level DataFrames according to user role and advisor scope."""
    if user is None:
        raise PermissionError("Authentication is required to access student records.")
    if user.role == "researcher":
        raise PermissionError("Researcher role is not authorized to access individual student records.")
    if user.role not in {"admin", "academic_staff"}:
        raise PermissionError(f"Role '{user.role}' is not authorized to access student records.")
    if df.empty or user.role == "admin":
        return df

    meta = _get_user_metadata(user.username)
    own_advisor_id = str(meta.get("advisor_id") or user.username)
    out = df.copy()

    if "advisor_id" in out.columns:
        out = out[out["advisor_id"].astype(str) == own_advisor_id]

    assigned_students = meta.get("assigned_students")
    if isinstance(assigned_students, list) and "id_student" in out.columns:
        allowed_ids = {int(sid) for sid in assigned_students}
        out = out[out["id_student"].isin(allowed_ids)]

    assigned_modules = meta.get("assigned_modules")
    if isinstance(assigned_modules, list) and "code_module" in out.columns:
        allowed_mods = {str(m) for m in assigned_modules}
        out = out[out["code_module"].astype(str).isin(allowed_mods)]

    return out.reset_index(drop=True)
