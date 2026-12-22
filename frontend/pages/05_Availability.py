"""Reservoir Water Availability page (Module 3 — Water Authority & Admin only)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    SUPPORTED_RESERVOIRS,
    api_request,
    badge_html,
    fmt_val,
    render_forecast_metadata,
    require_access,
    style_chart,
)

st.set_page_config(page_title="Availability · Water Resilience", page_icon="🏞️", layout="wide")
require_access(("Water Authority", "Admin"))

st.title("Reservoir Water Availability")
st.warning(
    "**Stale data warning:** The weekly reservoir dataset ends on **8 May 2025**. "
    "Forecasts reflect historical storage as of that date until newer official bulletins are added."
)

c1, c2 = st.columns([2, 1])
system_id = c1.selectbox("Select Reservoir", SUPPORTED_RESERVOIRS, index=2)
horizon_days = c2.selectbox("Forecast Horizon", [7, 28], format_func=lambda d: f"{d // 7} week(s) ahead ({d} days)")

forecast_res = None
if st.button("Generate Storage Forecast", type="primary"):
    try:
        forecast_res = api_request(
            "POST",
            "/api/v1/predict/availability",
            json_body={"system_id": system_id, "horizon_days": horizon_days},
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Latest Recorded Storage", fmt_val(forecast_res["details"].get("current_storage_mcm"), "MCM"))
        m2.metric("Forecast Storage", fmt_val(forecast_res["value"], "MCM"))
        pct = forecast_res["details"].get("pct_of_observed_max")
        m3.metric("% of Observed Max Storage", fmt_val(pct, "%", digits=1))
        if forecast_res.get("is_stale"):
            st.markdown(
                badge_html(
                    f"Stale data · ends {forecast_res['data_date']} ({forecast_res['details'].get('data_age_days', 'N/A')} days old)",
                    "warning",
                )
                + " "
                + badge_html("Forecast — no observed value yet", "info"),
                unsafe_allow_html=True,
            )
        render_forecast_metadata(forecast_res, is_future_forecast=True)
    except APIError as exc:
        st.error(f"Could not generate storage forecast: {exc.message}")

st.divider()
st.subheader(f"Weekly Live Storage History — {system_id}")
try:
    hist = api_request("GET", "/api/v1/history/reservoir", params={"system_id": system_id, "weeks": 156})
    df = pd.DataFrame(hist["rows"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["week_ending"],
            y=df["storage_mcm"],
            name="Observed Storage (MCM)",
            mode="lines",
            line=dict(color="#0284C7", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.10)",
        )
    )
    if forecast_res is not None:
        fig.add_trace(
            go.Scatter(
                x=[forecast_res["data_date"], forecast_res["target_date"]],
                y=[forecast_res["details"]["current_storage_mcm"], forecast_res["value"]],
                name="Projected Storage (Forecast)",
                mode="lines+markers",
                line=dict(dash="dash", color="#DC2626", width=2.5),
            )
        )
    style_chart(fig, xaxis_title="Week Ending", yaxis_title="Live Storage (MCM)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Latest record date: **{hist['data_end_date']}** (stale: {'Yes' if hist['is_stale'] else 'No'}).")
except APIError as exc:
    st.warning(f"Historical storage chart unavailable: {exc.message}")
