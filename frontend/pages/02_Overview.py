"""Overview dashboard page."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import (
    APIError,
    SUPPORTED_RESERVOIRS,
    api_request,
    badge_html,
    current_role,
    fetch_districts,
    fetch_freshness,
    fmt_val,
    require_access,
)

st.set_page_config(page_title="Overview · Water Resilience", page_icon="📊", layout="wide")
require_access(("General", "Water Authority", "Admin"))

fresh = fetch_freshness()
latest_obs = fresh["latest_complete_month"]
rain_target = fresh["latest_rain_forecast_month"]

st.title("District Overview")
st.caption(f"Quick snapshot using the latest complete climate records (through **{latest_obs}**).")

try:
    districts = fetch_districts()
except APIError as exc:
    st.error(f"Unable to load districts: {exc.message}")
    st.stop()

district_map = {f"{d['name']} ({d['id']})": d for d in districts}
selected_label = st.selectbox("Select District", list(district_map.keys()), index=2)
district = district_map[selected_label]

col1, col2, col3 = st.columns(3)

try:
    rain = api_request(
        "POST",
        "/api/v1/predict/rainfall",
        json_body={"district_id": district["id"], "target_month": rain_target},
    )
    dep = rain.get("details", {}).get("departure_pct")
    rain_future = rain["target_date"] > latest_obs
    col1.metric(
        f"Rainfall Forecast ({rain['target_date']})",
        fmt_val(rain["value"], "mm"),
        delta=f"{dep:+.1f}% vs normal" if dep is not None else "Not available (N/A)",
    )
    if rain_future:
        col1.markdown(badge_html("Forecast — no observed value yet", "info"), unsafe_allow_html=True)
    col1.caption(f"ML estimate · Version {rain['model_version']} · Data through {rain['data_date']}")
except APIError as exc:
    col1.warning(f"Rainfall outlook unavailable: {exc.message}")

try:
    drought = api_request(
        "POST",
        "/api/v1/predict/drought",
        json_body={"district_id": district["id"], "as_of": latest_obs},
    )
    cur_cls = drought["details"].get("current_class") or "Not available (N/A)"
    cur_spi3 = drought["details"].get("current_spi3")
    pred_cls = drought["value"]
    is_future = drought["target_date"] > latest_obs
    col2.metric(f"Current SPI-3 Status ({drought['data_date']})", cur_cls)
    col2.markdown(
        badge_html(f"{cur_cls} (observed SPI-3: {fmt_val(cur_spi3, '', digits=3)})", cur_cls.lower() if cur_cls in ("Low", "Medium", "High") else "info"),
        unsafe_allow_html=True,
    )
    col2.caption(
        f"Secondary model forecast ({drought['target_date']}): **{pred_cls}**"
        + (" (no observed value yet)" if is_future else "")
        + " — *Experimental - low reliability: in 2020-2025 tests only 9 of 364 High alerts were correct.*"
    )
except APIError as exc:
    col2.warning(f"Drought outlook unavailable: {exc.message}")

if current_role() in ("Water Authority", "Admin"):
    res_name = st.selectbox("Selected Reservoir (not linked to district)", SUPPORTED_RESERVOIRS, index=2)
    try:
        avail = api_request(
            "POST",
            "/api/v1/predict/availability",
            json_body={"system_id": res_name, "horizon_days": 7},
        )
        col3.metric(f"{res_name} Storage (+1 week)", fmt_val(avail["value"], "MCM"))
        if avail.get("is_stale"):
            col3.markdown(badge_html(f"Stale data · ends {avail['data_date']}", "warning"), unsafe_allow_html=True)
    except APIError as exc:
        col3.warning(f"Reservoir storage unavailable: {exc.message}")
else:
    col3.info("Reservoir storage and demand forecasts require a **Water Authority** or **Admin** account.")

st.divider()
st.subheader("Important Notices & Data Freshness")
st.warning("**Drought risk (experimental):** Meteorological SPI-3 estimate only, not an official declaration. On 2020–2025 test data, macro F1 was slightly below persistence, though High-risk recall improved.")
st.warning("**Reservoir storage (stale data):** Weekly reservoir records currently end on **8 May 2025**.")
st.info("**Water demand (Istanbul proxy):** Built from Istanbul municipal data for pipeline validation only — **not a Tamil Nadu forecast**.")
