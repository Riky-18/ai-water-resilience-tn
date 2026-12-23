"""HTTP client for the Water Resilience FastAPI backend.

Strictly communicates over HTTP only — no database or model imports.
Tokens are kept exclusively in st.session_state (never URLs or disk).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
SUPPORTED_RESERVOIRS = ["Aliyar", "Bhavanisagar", "Mettur", "Parambikulam", "Sholayar", "Vaigai"]
CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"
WATER_BLUE_PALETTE = ["#0284C7", "#0B3B60", "#38BDF8", "#0EA5E9", "#0369A1"]
LATEST_DATA_MONTH = "2025-12"
LATEST_RAIN_TARGET_MONTH = "2026-01"


def apply_theme() -> None:
    """Inject the single shared water-blue CSS file."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def badge_html(label: str, level: str = "info") -> str:
    cls = level.lower()
    if cls not in ("critical", "warning", "info", "high", "medium", "low", "safe"):
        cls = "info"
    return f'<span class="wr-badge wr-badge-{cls}">{label}</span>'


def style_chart(
    fig: Any,
    *,
    title: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 380,
) -> Any:
    """Apply consistent clean water-blue styling to Plotly figures."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, font=dict(color="#0B3B60", size=16)) if title else None,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        hovermode="x unified",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FBFE",
        font=dict(color="#0F2940"),
        colorway=WATER_BLUE_PALETTE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=48, r=24, t=56 if title else 36, b=48),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E6F2FA", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E6F2FA", zerolinecolor="#CBE4F6")
    return fig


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
    """Display missing values explicitly as Not available (N/A), never zero."""
    if is_missing(val):
        return "Not available (N/A)"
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


def fetch_freshness() -> dict[str, str]:
    try:
        return api_request("GET", "/api/v1/meta/freshness")
    except APIError:
        return {
            "latest_complete_month": LATEST_DATA_MONTH,
            "latest_rain_forecast_month": LATEST_RAIN_TARGET_MONTH,
            "latest_drought_forecast_month": "2026-03",
        }


def render_sidebar_session() -> None:
    apply_theme()
    with st.sidebar:
        st.markdown("### 💧 Water Resilience")
        st.caption("Tamil Nadu Decision Support")
        st.divider()
        if is_authenticated():
            st.markdown(f"**Account:** {st.session_state.get('user_email')}")
            st.markdown(f"**Role:** `{current_role()}`")
            if st.button("Sign out", use_container_width=True):
                logout()
                st.rerun()
        else:
            st.info("Sign in on the **Login** page to access forecasts and charts.")
        st.divider()
        st.caption(f"Connected service: `{API_BASE_URL}`")


def require_access(allowed_roles: tuple[str, ...] | None = None) -> None:
    render_sidebar_session()
    if not is_authenticated():
        st.warning("Please sign in on the **Login** page to continue.")
        st.stop()
    if allowed_roles and current_role() not in allowed_roles:
        st.error(
            f"Access restricted. This page is available to: **{', '.join(allowed_roles)}**. "
            f"Your current role is **{current_role()}**."
        )
        st.stop()


def render_forecast_metadata(res: dict[str, Any], *, is_future_forecast: bool = False) -> None:
    future_note = (
        f" &nbsp;|&nbsp; {badge_html('Forecast — no observed value yet', 'info')}"
        if is_future_forecast
        else ""
    )
    st.markdown(
        f"""
<div class="wr-meta-strip">
  <strong>Source type:</strong> {res.get('label', 'Not available (N/A)')}
  &nbsp;|&nbsp; <strong>Model version:</strong> {res.get('model_version', 'N/A')}
  &nbsp;|&nbsp; <strong>Latest data used:</strong> {res.get('data_date', 'N/A')}
  &nbsp;|&nbsp; <strong>Target period:</strong> {res.get('target_date', 'N/A')}
  &nbsp;|&nbsp; <strong>Unit:</strong> {res.get('unit', 'N/A')}{future_note}
</div>
""",
        unsafe_allow_html=True,
    )
    if res.get("limitation_note"):
        st.info(res["limitation_note"])
