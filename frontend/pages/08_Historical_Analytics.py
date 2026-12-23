"""Historical Analytics page (trends & seasonal boxplots)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import APIError, api_request, fetch_districts, require_access, style_chart

st.set_page_config(page_title="Historical Analytics · Water Resilience", page_icon="📈", layout="wide")
require_access(("General", "Water Authority", "Admin"))

st.title("Historical Climate Analytics")
st.caption("Explore monthly trends and seasonal patterns from NASA POWER historical observations.")

districts = fetch_districts()
district_map = {f"{d['name']} ({d['id']})": d for d in districts}

VAR_LABELS = {
    "rain_mm": "Monthly Rainfall (mm)",
    "T2M_mean": "Average Temperature (°C)",
    "RH2M_mean": "Relative Humidity (%)",
    "PS_mean": "Surface Pressure (kPa)",
    "WS10M_mean": "Wind Speed (m/s)",
    "spi_3": "SPI-3 Drought Index",
}

c1, c2, c3 = st.columns([2, 1, 1])
selected_label = c1.selectbox("Select District", list(district_map.keys()), index=2)
district = district_map[selected_label]
variable = c2.selectbox("Climate Variable", list(VAR_LABELS.keys()), format_func=lambda k: VAR_LABELS[k])
year_range = c3.slider("Year Range", 1981, 2026, (2010, 2026))

try:
    hist = api_request(
        "GET",
        "/api/v1/history/climate",
        params={"district_id": district["id"], "start_year": year_range[0], "end_year": year_range[1]},
    )
    df = pd.DataFrame(hist["rows"])
    st.caption(f"Source: {hist['data_source']} · Records shown: **{len(df):,} months**")

    fig_trend = px.line(df, x="month", y=variable)
    style_chart(
        fig_trend,
        title=f"{district['name']} — {VAR_LABELS[variable]} ({year_range[0]}–{year_range[1]})",
        xaxis_title="Month",
        yaxis_title=VAR_LABELS[variable],
        height=370,
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    fig_box = px.box(df, x="month_num", y=variable)
    style_chart(
        fig_box,
        title=f"Seasonal Pattern by Calendar Month — {VAR_LABELS[variable]}",
        xaxis_title="Calendar Month (1 = Jan, 12 = Dec)",
        yaxis_title=VAR_LABELS[variable],
        height=370,
    )
    st.plotly_chart(fig_box, use_container_width=True)
except APIError as exc:
    st.error(f"Could not load historical climate data: {exc.message}")
