"""Water Demand Forecasting page (Module 4 — ISTANBUL PROXY, Water Authority & Admin only)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    api_request,
    fmt_val,
    render_forecast_metadata,
    require_access,
)

st.set_page_config(page_title="Demand (Istanbul Proxy) · Water Resilience", page_icon="🚰", layout="wide")
require_access(("Water Authority", "Admin"))

st.title("Water Demand Forecasting — Istanbul Proxy (Module 4)")
st.error(
    "**ISTANBUL PROXY ONLY**: This module is trained on Istanbul municipal open data (`m³/day`). "
    "It validates the forecasting pipeline and **MUST NOT be presented as a Tamil Nadu demand forecast**."
)

if st.button("Run 7-Day Forecast (Istanbul Proxy)", type="primary"):
    try:
        res = api_request("POST", "/api/v1/predict/demand", json_body={"zone_id": "istanbul_proxy"})
        details = res.get("details", {})
        m1, m2, m3 = st.columns(3)
        m1.metric("30-Day Rolling Mean", fmt_val(details.get("rolling_30d_mean_m3"), "m³/day", digits=0))
        m2.metric("Mean 7-Day Forecast", fmt_val(details.get("mean_7d_forecast_m3"), "m³/day", digits=0))
        m3.metric("Change vs 30-Day Mean", fmt_val(details.get("change_vs_30d_pct"), "%", digits=2))
        render_forecast_metadata(res)

        fc_df = pd.DataFrame(res["value"])
        hist = api_request("GET", "/api/v1/history/demand", params={"days": 60})
        hist_df = pd.DataFrame(hist["rows"])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["demand_m3"], name="Observed (Istanbul proxy)", mode="lines"))
        fig.add_trace(go.Scatter(x=fc_df["target_date"], y=fc_df["predicted_m3"], name="ML Forecast (t+1..t+7)", mode="lines+markers"))
        fig.add_trace(go.Scatter(x=fc_df["target_date"], y=fc_df["seasonal_naive_m3"], name="Seasonal Naive Ref", mode="lines+markers", line=dict(dash="dot")))
        fig.update_layout(height=400, xaxis_title="Date", yaxis_title="Daily Consumption (m³/day)", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(fc_df, use_container_width=True)
    except APIError as exc:
        st.error(f"Prediction failed ({exc.status_code}): {exc.message}")
else:
    try:
        hist = api_request("GET", "/api/v1/history/demand", params={"days": 90})
        hist_df = pd.DataFrame(hist["rows"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["demand_m3"], name="Observed (Istanbul proxy)", mode="lines"))
        fig.update_layout(height=360, xaxis_title="Date", yaxis_title="Daily Consumption (m³/day)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Source end date: `{hist['data_end_date']}` · `is_stale = {hist['is_stale']}`")
    except APIError as exc:
        st.warning(f"History unavailable: {exc.message}")
