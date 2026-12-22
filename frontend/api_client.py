"""HTTP client for the Water Resilience FastAPI backend.

Strictly communicates over HTTP only — no database or model imports.
Tokens are kept exclusively in st.session_state (never URLs or disk).
"""

from __future__ import annotations

import math
import os
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SUPPORTED_RESERVOIRS = ["Aliyar", "Bhavanisagar", "Mettur", "Parambikulam", "Sholayar", "Vaigai"]


class APIError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def fmt_val(val: Any, unit: str = "", digits: int = 2) -> str:
    """Display missing values explicitly as Missing (N/A), never zero."""
    if is_missing(val):
        return "Missing (N/A)"
    if isinstance(val, (int, float)):
        text = f"{val:,.{digits}f}" if isinstance(val, float) else f"{val:,}"
    else:
        text = str(val)
    return f"{text} {unit}".strip()


def save_session(token_data: dict[str, Any], email: str) -> None:
    st.session_state["access_token"] = token_data["access_token"]
    st.session_state["refresh_token"] = token_data["refresh_token"]
    st.session_state["user_role"] = token_data["role"]
    st.session_state["user_email"] = email


def clear_session() -> None:
    for k in ("access_token", "refresh_token", "user_role", "user_email"):
        st.session_state.pop(k, None)


def is_authenticated() -> bool:
    return bool(st.session_state.get("access_token"))


def current_role() -> str | None:
    return st.session_state.get("user_role")


def _try_refresh() -> bool:
    rt = st.session_state.get("refresh_token")
    if not rt:
        return False
    try:
        r = requests.post(f"{API_BASE_URL}/api/v1/auth/refresh", json={"refresh_token": rt}, timeout=15)
        if r.status_code == 200:
            data = r.json()
            st.session_state["access_token"] = data["access_token"]
            st.session_state["refresh_token"] = data["refresh_token"]
            st.session_state["user_role"] = data["role"]
            return True
    except requests.RequestException:
        pass
    clear_session()
    return False


def api_request(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    auth: bool = True,
    _retried: bool = False,
) -> Any:
    headers: dict[str, str] = {}
    if auth:
        token = st.session_state.get("access_token")
        if token:
            headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.request(
            method=method.upper(),
            url=f"{API_BASE_URL}{path}",
            json=json_body,
            params=params,
            headers=headers,
            timeout=30,
        )
    except requests.RequestException as exc:
        raise APIError(0, f"Cannot reach backend API at {API_BASE_URL}: {exc}") from exc

    if resp.status_code == 401 and auth and not _retried and _try_refresh():
        return api_request(method, path, json_body=json_body, params=params, auth=True, _retried=True)

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise APIError(resp.status_code, str(detail))

    return resp.json()


def health_check() -> bool:
    try:
        data = api_request("GET", "/health", auth=False)
        return data.get("status") == "ok"
    except APIError:
        return False


def register(email: str, password: str) -> dict[str, Any]:
    return api_request("POST", "/api/v1/auth/register", json_body={"email": email, "password": password}, auth=False)


def login(email: str, password: str) -> dict[str, Any]:
    data = api_request("POST", "/api/v1/auth/login", json_body={"email": email, "password": password}, auth=False)
    save_session(data, email)
    return data


def logout() -> None:
    if is_authenticated():
        try:
            api_request("POST", "/api/v1/auth/logout", json_body={"refresh_token": st.session_state.get("refresh_token")})
        except APIError:
            pass
    clear_session()


def fetch_districts() -> list[dict[str, Any]]:
    return api_request("GET", "/api/v1/districts")


def render_sidebar_session() -> None:
    with st.sidebar:
        st.caption(f"API: `{API_BASE_URL}`")
        if is_authenticated():
            st.success(f"Signed in: **{st.session_state.get('user_email')}**\n\nRole: `{current_role()}`")
            if st.button("Sign out", use_container_width=True):
                logout()
                st.rerun()
        else:
            st.info("Not signed in. Open **Login** page to continue.")


def require_access(allowed_roles: tuple[str, ...] | None = None) -> None:
    render_sidebar_session()
    if not is_authenticated():
        st.warning("Please sign in on the **Login** page first.")
        st.stop()
    if allowed_roles and current_role() not in allowed_roles:
        st.error(f"Access denied. This page requires role: {', '.join(allowed_roles)}. Your role: `{current_role()}`.")
        st.stop()


def render_forecast_metadata(res: dict[str, Any]) -> None:
    cols = st.columns(4)
    cols[0].caption(f"**Label:** {res.get('label', 'Missing (N/A)')}")
    cols[1].caption(f"**Model version:** `{res.get('model_version', 'Missing (N/A)')}`")
    cols[2].caption(f"**Data date:** `{res.get('data_date', 'Missing (N/A)')}`")
    cols[3].caption(f"**Unit:** `{res.get('unit', 'Missing (N/A)')}`")
    if res.get("limitation_note"):
        st.info(res["limitation_note"])
