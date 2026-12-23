"""Rainfall Prediction page (Module 1)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    api_request,
    fetch_districts,
    fetch_freshness,
    fmt_val,
    render_forecast_metadata,
    require_access,
    style_chart,
)

st.set_page_config(page_title="Rainfall · Water Resilience", page_icon="🌧️", layout="wide")
require_access(("General", "Water Authority", "Admin"))

fresh = fetch_freshness()
latest_obs = fresh["latest_complete_month"]
rain_target_default = fresh["latest_rain_forecast_month"]

st.title("Rainfall Forecast")
st.caption(
    f"One-month-ahead district rainfall estimate vs historical normal (1981–2014). "
    f"Latest complete data: **{latest_obs}**."
)

districts = fetch_districts()
district_map = {f"{d['name']} ({d['id']})": d for d in districts}

c1, c2 = st.columns([2, 1])
selected_label = c1.selectbox("Select District", list(district_map.keys()), index=2)
district = district_map[selected_label]

months = [m.strftime("%Y-%m") for m in pd.date_range("2020-01-01", f"{rain_target_default}-01", freq="MS")]
target_month = c2.selectbox("Forecast Month", months, index=len(months) - 1)

if st.button("Generate Rainfall Forecast", type="primary"):
    try:
        res = api_request(
            "POST",
            "/api/v1/predict/rainfall",
            json_body={"district_id": district["id"], "target_month": target_month},
        )
        is_future = res["target_date"] > latest_obs
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Rainfall", fmt_val(res["value"], "mm/month"))
        m2.metric("Historical Normal", fmt_val(res["details"].get("district_normal_mm"), "mm/month"))
        dep = res["details"].get("departure_pct")
        m3.metric("Difference from Normal", fmt_val(dep, "%", digits=1))
        if is_future:
            st.info(
                f"**Forecast — no observed value yet:** `{res['target_date']}` is beyond the latest complete "
                f"climate record (`{latest_obs}`)."
            )
        render_forecast_metadata(res, is_future_forecast=is_future)
    except APIError as exc:
        st.error(f"Could not generate rainfall forecast: {exc.message}")

st.divider()
st.subheader(f"Observed Rainfall vs Historical Normal — {district['name']}")
try:
    hist = api_request(
        "GET",
        "/api/v1/history/climate",
        params={"district_id": district["id"], "start_year": 2020, "end_year": 2026},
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
