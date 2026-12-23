"""Rule-Based Recommendations page (Module 5 — R1 to R7)."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import (
    APIError,
    SUPPORTED_RESERVOIRS,
    api_request,
    badge_html,
    fetch_districts,
    fmt_val,
    require_access,
)

st.set_page_config(page_title="Recommendations · Water Resilience", page_icon="🧭", layout="wide")
require_access(("General", "Water Authority", "Admin"))

st.title("Water Conservation Recommendations")
st.caption("Transparent rule-based advice (Rules R1–R7). Missing data is shown as unavailable and never treated as zero.")

districts = fetch_districts()
district_map = {f"{d['name']} ({d['id']})": d for d in districts}

c1, c2, c3, c4 = st.columns(4)
selected_label = c1.selectbox("Select District", list(district_map.keys()), index=2)
district = district_map[selected_label]
res_opt = c2.selectbox("Selected Reservoir (not linked to district)", ["(None)"] + SUPPORTED_RESERVOIRS)
ag_opt = c3.selectbox("Agricultural District?", ["Unknown", "Yes", "No"])
gw_opt = c4.selectbox("Groundwater Status", ["Unknown", "Safe", "Semi-Critical", "Critical", "Over-Exploited"])

params: dict = {"district_id": district["id"]}
if res_opt != "(None)":
    params["system_id"] = res_opt
if ag_opt != "Unknown":
    params["agricultural"] = ag_opt == "Yes"
if gw_opt != "Unknown":
    params["gw_category"] = gw_opt

if st.button("Get Recommendations", type="primary"):
    try:
        res = api_request("GET", "/api/v1/recommendations", params=params)
        st.subheader("Inputs Used")
        ctx = res["context_used"]
        mcols = st.columns(4)
        mcols[0].metric("Rain vs Normal", fmt_val(ctx.get("rain_departure_pct"), "%", digits=1))
        mcols[1].metric("Current SPI-3 Class (observed)", ctx.get("drought") or "Not available (N/A)")
        mcols[2].metric("Reservoir Storage %", fmt_val(ctx.get("storage_pct"), "%", digits=1))
        mcols[3].metric("Local Demand Change", fmt_val(ctx.get("demand_change_pct"), "%", digits=1))
        st.caption("Rules use the **current observed SPI-3 class** (not the experimental drought model forecast).")
        if ctx.get("missing_inputs"):
            st.info(
                "Some inputs are missing and were **not replaced with zero**: "
                f"{', '.join(ctx['missing_inputs'])}."
            )

        st.divider()
        st.subheader("Actionable Advice (Rule-based advice)")
        for card in res["recommendations"]:
            sev = card["severity"]
            sev_label = {"critical": "Critical", "warning": "Warning", "info": "Info"}.get(sev, sev.title())
            st.markdown(
                f"""
<div class="wr-card wr-card-{sev}">
  {badge_html(sev_label, sev)} &nbsp; {badge_html(card['rule_id'], 'info')} &nbsp; <small style="color:#486B8A;"><em>{card['label']}</em></small>
  <div class="wr-card-title">{card['message']}</div>
  <div class="wr-card-meta">Why shown: {card['condition']}</div>
</div>
""",
                unsafe_allow_html=True,
            )
    except APIError as exc:
        st.error(f"Could not generate recommendations: {exc.message}")
