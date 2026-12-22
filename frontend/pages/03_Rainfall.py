"""Rainfall Prediction page (Module 1)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    api_request,
    fetch_districts,
    fmt_val,
    render_forecast_metadata,
    require_access,
    style_chart,
)

st.set_page_config(page_title="Rainfall · Water Resilience", page_icon="🌧️", layout="wide")
require_access(("General", "Water Authority", "Admin"))

st.title("Rainfall Forecast")
st.caption("One-month-ahead district rainfall estimate compared against the historical normal (1981–2014).")

districts = fetch_districts()
district_map = {f"{d['name']} ({d['id']})": d for d in districts}

c1, c2 = st.columns([2, 1])
selected_label = c1.selectbox("Select District", list(district_map.keys()), index=2)
district = district_map[selected_label]

months = [f"{y}-{m:02d}" for y in range(2020, 2026) for m in range(1, 13)]
target_month = c2.selectbox("Forecast Month", months, index=len(months) - 1)

if st.button("Generate Rainfall Forecast", type="primary"):
    try:
        res = api_request(
            "POST",
            "/api/v1/predict/rainfall",
            json_body={"district_id": district["id"], "target_month": target_month},
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Rainfall", fmt_val(res["value"], "mm/month"))
        m2.metric("Historical Normal", fmt_val(res["details"].get("district_normal_mm"), "mm/month"))
        dep = res["details"].get("departure_pct")
        m3.metric("Difference from Normal", fmt_val(dep, "%", digits=1))
        render_forecast_metadata(res)
    except APIError as exc:
        st.error(f"Could not generate rainfall forecast: {exc.message}")

st.divider()
st.subheader(f"Observed Rainfall vs Historical Normal — {district['name']}")
try:
    hist = api_request(
        "GET",
        "/api/v1/history/climate",
        params={"district_id": district["id"], "start_year": 2020, "end_year": 2025},
    )
    df = pd.DataFrame(hist["rows"])
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["month"], y=df["rain_mm"], name="Observed Rainfall (mm)", marker_color="#0284C7"))
    fig.add_trace(
        go.Scatter(
            x=df["month"],
            y=df["rain_clim_mm"],
            name="Historical Normal (mm)",
            mode="lines",
            line=dict(color="#0B3B60", width=2.5),
        )
    )
    style_chart(fig, xaxis_title="Month", yaxis_title="Rainfall (mm/month)")
    st.plotly_chart(fig, use_container_width=True)
except APIError as exc:
    st.warning(f"Historical rainfall chart unavailable: {exc.message}")
