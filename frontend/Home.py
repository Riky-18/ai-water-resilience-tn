"""Streamlit entrypoint for AI for Water Resilience & Smart Resource Management."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import badge_html, current_role, health_check, is_authenticated, render_sidebar_session

st.set_page_config(
    page_title="Water Resilience Dashboard (Tamil Nadu)",
    page_icon="💧",
    layout="wide",
)

render_sidebar_session()

st.markdown(
    """
<div class="wr-hero">
  <h2>Tamil Nadu Water Resilience Dashboard</h2>
  <p>Rainfall outlook, meteorological drought risk, reservoir storage forecasts, and rule-based conservation guidance.</p>
</div>
""",
    unsafe_allow_html=True,
)

api_ok = health_check()
if api_ok:
    st.markdown(f"Service status: {badge_html('Online', 'safe')}", unsafe_allow_html=True)
else:
    st.error("The backend service is currently offline. Please start the FastAPI server and refresh this page.")

st.markdown("### Explore the Dashboard")

if is_authenticated():
    role = current_role()
    st.write(f"Signed in as **{role}**. Choose a section from the left sidebar:")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
<div class="wr-card wr-card-info">
  <div class="wr-card-title">Overview & Climate Outlook</div>
  <p>District snapshot, next-month rainfall forecast vs historical normal, and 3-month drought risk outlook (<strong>experimental</strong>).</p>
</div>
<div class="wr-card wr-card-info">
  <div class="wr-card-title">Recommendations & Historical Analytics</div>
  <p>Explainable rule-based advice (R1–R7) plus monthly trends and seasonal patterns across Tamil Nadu districts.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    with c2:
        if role in ("Water Authority", "Admin"):
            st.markdown(
                """
<div class="wr-card wr-card-warning">
  <div class="wr-card-title">Reservoir Availability (Authority / Admin)</div>
  <p>1- and 4-week live storage forecasts for 6 major reservoirs. <strong>Stale data:</strong> source ends 8 May 2025.</p>
</div>
<div class="wr-card wr-card-warning">
  <div class="wr-card-title">Water Demand — Istanbul Proxy (Authority / Admin)</div>
  <p>7-day daily demand forecast using Istanbul municipal data. <strong>Not a Tamil Nadu forecast.</strong></p>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
<div class="wr-card wr-card-info">
  <div class="wr-card-title">Authority & Admin Views</div>
  <p>Reservoir availability forecasts, demand proxy forecasts, and the security audit log require Water Authority or Admin permissions.</p>
</div>
""",
                unsafe_allow_html=True,
            )
        if role == "Admin":
            st.markdown(
                """
<div class="wr-card wr-card-info">
  <div class="wr-card-title">Admin Audit Log</div>
  <p>Review recent sign-in activity, prediction requests, and access events.</p>
</div>
""",
                unsafe_allow_html=True,
            )
else:
    st.info("Open **01 Login** in the left sidebar to sign in or create a free **General** account.")
