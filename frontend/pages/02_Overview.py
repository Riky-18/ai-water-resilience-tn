"""Overview dashboard page."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import (
    APIError,
    SUPPORTED_RESERVOIRS,
    api_request,
    current_role,
    fetch_districts,
    fmt_val,
    require_access,
)

st.set_page_config(page_title="Overview · Water Resilience", page_icon="📊", layout="wide")
require_access(("General", "Water Authority", "Admin"))

st.title("Overview")

try:
    districts = fetch_districts()
except APIError as exc:
    st.error(f"Failed to load districts: {exc.message}")
    st.stop()

district_map = {f"{d['name']} ({d['id']})": d for d in districts}
selected_label = st.selectbox("Select District", list(district_map.keys()), index=2)
district = district_map[selected_label]

col1, col2, col3 = st.columns(3)

try:
    rain = api_request(
        "POST",
        "/api/v1/predict/rainfall",
        json_body={"district_id": district["id"], "target_month": "2025-12"},
    )
    dep = rain.get("details", {}).get("departure_pct")
    col1.metric(
        "Rainfall Forecast (2025-12)",
        fmt_val(rain["value"], "mm"),
        delta=f"{dep:+.1f}% vs normal" if dep is not None else "Missing (N/A)",
    )
    col1.caption(f"ML estimate · `{rain['model_version']}` · data: `{rain['data_date']}`")
except APIError as exc:
    col1.warning(f"Rainfall unavailable: {exc.message}")

try:
    drought = api_request(
        "POST",
        "/api/v1/predict/drought",
        json_body={"district_id": district["id"], "as_of": "2025-09"},
    )
    cls_val = drought["value"]
    color_emoji = {"Low": "🟢", "Medium": "🟠", "High": "🔴"}.get(cls_val, "⚪")
    col2.metric("Drought Risk (t+3, Experimental)", f"{color_emoji} {cls_val}")
    col2.caption(f"EXPERIMENTAL · `{drought['model_version']}` · data: `{drought['data_date']}`")
except APIError as exc:
    col2.warning(f"Drought unavailable: {exc.message}")

if current_role() in ("Water Authority", "Admin"):
    res_name = st.selectbox("Reservoir (Authority/Admin)", SUPPORTED_RESERVOIRS, index=2)
    try:
        avail = api_request(
            "POST",
            "/api/v1/predict/availability",
            json_body={"system_id": res_name, "horizon_days": 7},
        )
        col3.metric(f"{res_name} Storage (+7d)", fmt_val(avail["value"], "MCM"))
        if avail.get("is_stale"):
            col3.warning(f"STALE DATA — ends `{avail['data_date']}`")
    except APIError as exc:
        col3.warning(f"Availability unavailable: {exc.message}")
else:
    col3.info("Reservoir & Demand details require **Water Authority** or **Admin** role.")

st.divider()
st.subheader("Data Freshness & Limitations")
st.warning("**Drought (`m2_drought`)**: EXPERIMENTAL — macro F1 on 2020–2025 test was below persistence.")
st.warning("**Reservoir (`m3_availability`)**: STALE DATA — weekly panel ends `2025-05-08`.")
st.info("**Demand (`m4_demand`)**: **Istanbul proxy** only — not a Tamil Nadu forecast.")
