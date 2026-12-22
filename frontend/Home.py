"""Streamlit entrypoint for AI for Water Resilience & Smart Resource Management."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import current_role, health_check, is_authenticated, render_sidebar_session

st.set_page_config(
    page_title="Water Resilience Dashboard (Tamil Nadu)",
    page_icon="💧",
    layout="wide",
)

render_sidebar_session()

st.title("AI for Water Resilience & Smart Resource Management")
st.caption("Tamil Nadu decision-support MVP · All predictions via secured FastAPI backend")

api_ok = health_check()
if api_ok:
    st.success("Backend API status: **Online**")
else:
    st.error("Backend API status: **Offline** — start FastAPI with `uvicorn backend.app.main:app --reload`.")

st.markdown("### Available Pages (Role-Based)")
if is_authenticated():
    role = current_role()
    st.write(f"You are signed in with role **`{role}`**. Use the sidebar to open:")
    st.markdown(
        """
- **Overview** — District summary, latest rainfall & drought status, data freshness
- **Rainfall** — Next-month rainfall estimate vs district climatology normal
- **Drought** — SPI-3 drought class at `t+3` (**EXPERIMENTAL**)
- **Recommendations** — Explainable rule-based advice (`R1`–`R7`)
- **Historical Analytics** — Trends and seasonal boxplots (`NASA POWER`)
"""
    )
    if role in ("Water Authority", "Admin"):
        st.markdown(
            """
- **Availability** — Reservoir live storage forecast (`1` & `4` weeks, **STALE DATA: ends 2025-05-08**)
- **Demand** — 7-day daily demand forecast (**ISTANBUL PROXY only — not Tamil Nadu**)
"""
        )
    if role == "Admin":
        st.markdown("- **Admin** — Append-only security audit log")
else:
    st.info("Open **01 Login** in the sidebar to sign in or register a **General** account.")
