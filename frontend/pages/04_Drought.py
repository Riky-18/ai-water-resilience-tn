"""Drought Risk Classification page (Module 2 — EXPERIMENTAL)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    APIError,
    api_request,
    badge_html,
    fetch_districts,
    fetch_freshness,
    fmt_val,
    render_forecast_metadata,
    require_access,
    style_chart,
)

st.set_page_config(page_title="Drought · Water Resilience", page_icon="🌵", layout="wide")
require_access(("General", "Water Authority", "Admin"))

fresh = fetch_freshness()
latest_obs = fresh["latest_complete_month"]

st.title("Drought Risk Outlook")
st.warning(
    "**Experimental model:** Estimates meteorological SPI-3 drought risk 3 months ahead — not an official "
    "government drought declaration. On 2020–2025 test data, macro F1 was below the persistence baseline "
    "(0.3216 vs 0.3537), though High-risk event recall improved (0.1765 vs 0.0000)."
)

districts = fetch_districts()
district_map = {f"{d['name']} ({d['id']})": d for d in districts}

c1, c2 = st.columns([2, 1])
selected_label = c1.selectbox("Select District", list(district_map.keys()), index=2)
district = district_map[selected_label]

# Allow and default to the latest complete month with SPI-3, matching Recommendations
months = [m.strftime("%Y-%m") for m in pd.date_range("2020-01-01", f"{latest_obs}-01", freq="MS")]
as_of = c2.selectbox("Based on Data Through (predicts 3 months ahead)", months, index=len(months) - 1)

if st.button("Load SPI-3 Status & Forecast", type="primary"):
    try:
        res = api_request(
            "POST",
            "/api/v1/predict/drought",
            json_body={"district_id": district["id"], "as_of": as_of},
        )
        cls_val = res["value"]
        is_future = res["target_date"] > latest_obs
        cur_cls = res["details"].get("current_class") or "Not available (N/A)"
        cur_spi3 = res["details"].get("current_spi3")

        st.subheader(f"Current SPI-3 Status (Observed Data: {res['data_date']})")
        m1, m2 = st.columns(2)
        m1.metric(f"Current Drought Class ({res['data_date']})", cur_cls)
        m1.markdown(
            badge_html(f"{cur_cls} (observed SPI-3)", cur_cls.lower() if cur_cls in ("Low", "Medium", "High") else "info"),
            unsafe_allow_html=True,
        )
        m2.metric(f"Current SPI-3 Value ({res['data_date']})", fmt_val(cur_spi3, "", digits=3))
        st.caption("Recommendations use this **current observed SPI-3 class**, not the experimental model forecast below.")

        st.divider()
        st.subheader(f"Secondary: 3-Month Model Forecast ({res['target_date']})")
        st.warning(
            "**Experimental - low reliability: in 2020-2025 tests only 9 of 364 High alerts were correct.**"
        )
        if is_future:
            st.info(
                f"**Forecast — no observed value yet:** `{res['target_date']}` is beyond the latest complete "
                f"climate record (`{latest_obs}`)."
            )
        f1, f2 = st.columns([1, 2])
        f1.metric(f"Model Forecast ({res['target_date']})", cls_val)
        f1.markdown(
            badge_html(f"{cls_val} (forecast)", cls_val.lower())
            + " "
            + badge_html("Experimental", "warning"),
            unsafe_allow_html=True,
        )
        render_forecast_metadata(res, is_future_forecast=is_future)

        probs = res["details"].get("probabilities", {})
        if probs:
            prob_df = pd.DataFrame([{"Risk Level": k, "Probability": v} for k, v in probs.items()])
            fig_p = px.bar(
                prob_df,
                x="Risk Level",
                y="Probability",
                range_y=[0, 1],
                color="Risk Level",
                color_discrete_map={"Low": "#0284C7", "Medium": "#D97706", "High": "#DC2626"},
                text_auto=".2f",
            )
            style_chart(
                fig_p,
                title=f"Model Probabilities for {res['target_date']} (Experimental)"
                + (" — no observed value yet" if is_future else ""),
                xaxis_title="Drought Risk Class",
                yaxis_title="Probability",
                height=340,
            )
            st.plotly_chart(fig_p, use_container_width=True)
    except APIError as exc:
        st.error(f"Could not generate drought outlook: {exc.message}")

st.divider()
st.subheader(f"Historical SPI-3 Drought Index — {district['name']}")
try:
    hist = api_request(
        "GET",
        "/api/v1/history/climate",
        params={"district_id": district["id"], "start_year": 2015, "end_year": 2026},
    )
    df = pd.DataFrame(hist["rows"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["month"],
            y=df["spi_3"],
            name="SPI-3 Index",
            mode="lines",
            line=dict(color="#0284C7", width=2),
        )
    )
    fig.add_hline(y=-1.0, line_dash="dash", line_color="#D97706", annotation_text="Medium Risk (-1.0)")
    fig.add_hline(y=-1.5, line_dash="dash", line_color="#DC2626", annotation_text="High Risk (-1.5)")
    style_chart(fig, xaxis_title="Month", yaxis_title="SPI-3 Value", height=360)
    st.plotly_chart(fig, use_container_width=True)
except APIError as exc:
    st.warning(f"Historical SPI-3 chart unavailable: {exc.message}")
