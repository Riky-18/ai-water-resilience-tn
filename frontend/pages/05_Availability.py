"""Reservoir Water Availability page (Module 3 — Water Authority & Admin only)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    SUPPORTED_RESERVOIRS,
    api_request,
    fmt_val,
    render_forecast_metadata,
    require_access,
)

st.set_page_config(page_title="Availability · Water Resilience", page_icon="🏞️", layout="wide")
require_access(("Water Authority", "Admin"))

st.title("Reservoir Water Availability (Module 3)")
st.warning(
    "**STALE DATA**: The weekly reservoir panel (`nameissakthi/tn-water-panels`) ends on **`2025-05-08`**. "
    "Treat forecasts as historical-data demonstrations until newer CWC/state bulletins are ingested."
)

c1, c2 = st.columns([2, 1])
system_id = c1.selectbox("Reservoir", SUPPORTED_RESERVOIRS, index=2)
horizon_days = c2.selectbox("Horizon", [7, 28], format_func=lambda d: f"{d // 7} week(s) ({d} days)")

forecast_res = None
if st.button("Run Storage Forecast", type="primary"):
    try:
        forecast_res = api_request(
            "POST",
            "/api/v1/predict/availability",
            json_body={"system_id": system_id, "horizon_days": horizon_days},
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Current Storage", fmt_val(forecast_res["details"].get("current_storage_mcm"), "MCM"))
        m2.metric("Forecast Storage", fmt_val(forecast_res["value"], "MCM"))
        pct = forecast_res["details"].get("pct_of_observed_max")
        m3.metric("% of Observed Train Max", fmt_val(pct, "%", digits=1))
        if forecast_res.get("is_stale"):
            st.error(
                f"STALE DATA WARNING: Data date is `{forecast_res['data_date']}` "
                f"({forecast_res['details'].get('data_age_days', 'N/A')} days old)."
            )
        render_forecast_metadata(forecast_res)
    except APIError as exc:
        st.error(f"Prediction failed ({exc.status_code}): {exc.message}")

st.divider()
st.subheader(f"Historical Weekly Live Storage — {system_id}")
try:
    hist = api_request("GET", "/api/v1/history/reservoir", params={"system_id": system_id, "weeks": 156})
    df = pd.DataFrame(hist["rows"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["week_ending"], y=df["storage_mcm"], name="Observed Storage (MCM)", mode="lines"))
    if forecast_res is not None:
        fig.add_trace(
            go.Scatter(
                x=[forecast_res["data_date"], forecast_res["target_date"]],
                y=[forecast_res["details"]["current_storage_mcm"], forecast_res["value"]],
                name="ML Forecast",
                mode="lines+markers",
                line=dict(dash="dash", color="red"),
            )
        )
    fig.update_layout(height=380, xaxis_title="Week Ending", yaxis_title="Live Storage (MCM)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Source end date: `{hist['data_end_date']}` · `is_stale = {hist['is_stale']}`")
except APIError as exc:
    st.warning(f"History unavailable: {exc.message}")
