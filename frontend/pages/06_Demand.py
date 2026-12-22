"""Water Demand Forecasting page (Module 4 — ISTANBUL PROXY, Water Authority & Admin only)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    api_request,
    badge_html,
    fmt_val,
    render_forecast_metadata,
    require_access,
    style_chart,
)

st.set_page_config(page_title="Demand (Istanbul Proxy) · Water Resilience", page_icon="🚰", layout="wide")
require_access(("Water Authority", "Admin"))

st.title("Water Demand Forecast — Istanbul Proxy")
st.error(
    "**Istanbul proxy only:** Trained on Istanbul municipal open data (`m³/day`) to demonstrate the "
    "forecasting pipeline. **Do not present these numbers as Tamil Nadu water demand.**"
)

if st.button("Generate 7-Day Forecast (Istanbul Proxy)", type="primary"):
    try:
        res = api_request("POST", "/api/v1/predict/demand", json_body={"zone_id": "istanbul_proxy"})
        details = res.get("details", {})
        m1, m2, m3 = st.columns(3)
        m1.metric("30-Day Average", fmt_val(details.get("rolling_30d_mean_m3"), "m³/day", digits=0))
        m2.metric("7-Day Forecast Mean", fmt_val(details.get("mean_7d_forecast_m3"), "m³/day", digits=0))
        m3.metric("Change vs 30-Day Avg", fmt_val(details.get("change_vs_30d_pct"), "%", digits=2))
        st.markdown(
            badge_html("Istanbul Proxy — Not Tamil Nadu", "high")
            + " "
            + badge_html("Forecast — no observed value yet", "info"),
            unsafe_allow_html=True,
        )
        render_forecast_metadata(res, is_future_forecast=True)

        fc_df = pd.DataFrame(res["value"])
        hist = api_request("GET", "/api/v1/history/demand", params={"days": 60})
        hist_df = pd.DataFrame(hist["rows"])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["demand_m3"], name="Observed (Istanbul proxy)", mode="lines"))
        fig.add_trace(
            go.Scatter(
                x=fc_df["target_date"],
                y=fc_df["predicted_m3"],
                name="ML Forecast (Next 7 Days)",
                mode="lines+markers",
                line=dict(color="#DC2626", width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_df["target_date"],
                y=fc_df["seasonal_naive_m3"],
                name="Last Week Same Day (Reference)",
                mode="lines+markers",
                line=dict(dash="dot", color="#486B8A"),
            )
        )
        style_chart(fig, xaxis_title="Date", yaxis_title="Daily Consumption (m³/day)", height=400)
        st.plotly_chart(fig, use_container_width=True)

        display_df = fc_df.rename(
            columns={
                "horizon_day": "Days Ahead",
                "target_date": "Forecast Date",
                "predicted_m3": "Forecast (m³/day)",
                "seasonal_naive_m3": "Reference (m³/day)",
                "algorithm": "Model",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    except APIError as exc:
        st.error(f"Could not generate demand forecast: {exc.message}")
else:
    try:
        hist = api_request("GET", "/api/v1/history/demand", params={"days": 90})
        hist_df = pd.DataFrame(hist["rows"])
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist_df["date"],
                y=hist_df["demand_m3"],
                name="Observed (Istanbul proxy)",
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(2, 132, 199, 0.10)",
            )
        )
        style_chart(fig, title="Recent Daily Consumption (Istanbul Proxy)", xaxis_title="Date", yaxis_title="Daily Consumption (m³/day)", height=360)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Latest record date: **{hist['data_end_date']}** (stale: {'Yes' if hist['is_stale'] else 'No'}).")
    except APIError as exc:
        st.warning(f"Historical demand chart unavailable: {exc.message}")
