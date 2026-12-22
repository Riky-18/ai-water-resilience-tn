"""Drought Risk Classification page (Module 2 — EXPERIMENTAL)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    api_request,
    fetch_districts,
    fmt_val,
    render_forecast_metadata,
    require_access,
)

st.set_page_config(page_title="Drought · Water Resilience", page_icon="🌵", layout="wide")
require_access(("General", "Water Authority", "Admin"))

st.title("Drought Risk Prediction (Module 2)")
st.warning(
    "**EXPERIMENTAL**: Meteorological SPI-3 drought risk only (not an official government declaration). "
    "On 2020–2025 test data, macro F1 was below persistence (0.3216 vs 0.3537), though High-drought recall "
    "improved (0.1765 vs 0.0000)."
)

districts = fetch_districts()
district_map = {f"{d['name']} ({d['id']})": d for d in districts}

c1, c2 = st.columns([2, 1])
selected_label = c1.selectbox("District", list(district_map.keys()), index=2)
district = district_map[selected_label]

months = [f"{y}-{m:02d}" for y in range(2020, 2026) for m in range(1, 13) if (y, m) <= (2025, 9)]
as_of = c2.selectbox("As-Of Month (predicts t+3)", months, index=len(months) - 1)

if st.button("Run Drought Risk Forecast", type="primary"):
    try:
        res = api_request(
            "POST",
            "/api/v1/predict/drought",
            json_body={"district_id": district["id"], "as_of": as_of},
        )
        cls_val = res["value"]
        badge = {"Low": "🟢 LOW", "Medium": "🟠 MEDIUM", "High": "🔴 HIGH"}.get(cls_val, str(cls_val))
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Class (t+3)", badge)
        m2.metric("Current SPI-3", fmt_val(res["details"].get("current_spi3"), "", digits=3))
        m3.metric("Current Class", str(res["details"].get("current_class") or "Missing (N/A)"))
        render_forecast_metadata(res)

        probs = res["details"].get("probabilities", {})
        if probs:
            prob_df = pd.DataFrame([{"Class": k, "Probability": v} for k, v in probs.items()])
            fig_p = px.bar(
                prob_df,
                x="Class",
                y="Probability",
                range_y=[0, 1],
                title=f"Class Probabilities for {res['target_date']} (t+3)",
                text_auto=".2f",
            )
            st.plotly_chart(fig_p, use_container_width=True)
    except APIError as exc:
        st.error(f"Prediction failed ({exc.status_code}): {exc.message}")

st.divider()
st.subheader("Historical SPI-3 Trend")
try:
    hist = api_request(
        "GET",
        "/api/v1/history/climate",
        params={"district_id": district["id"], "start_year": 2015, "end_year": 2025},
    )
    df = pd.DataFrame(hist["rows"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["month"], y=df["spi_3"], name="SPI-3", mode="lines"))
    fig.add_hline(y=-1.0, line_dash="dash", line_color="orange", annotation_text="Medium (-1.0)")
    fig.add_hline(y=-1.5, line_dash="dash", line_color="red", annotation_text="High (-1.5)")
    fig.update_layout(height=360, xaxis_title="Month", yaxis_title="SPI-3", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
except APIError as exc:
    st.warning(f"History unavailable: {exc.message}")
