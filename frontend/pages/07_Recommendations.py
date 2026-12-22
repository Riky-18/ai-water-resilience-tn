"""Rule-Based Recommendations page (Module 5 — R1 to R7)."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import (
    APIError,
    SUPPORTED_RESERVOIRS,
    api_request,
    fetch_districts,
    fmt_val,
    require_access,
)

st.set_page_config(page_title="Recommendations · Water Resilience", page_icon="🧭", layout="wide")
require_access(("General", "Water Authority", "Admin"))

st.title("Water Management Recommendations (Module 5)")
st.caption("Explainable rule engine (`R1`–`R7`) · Labelled **Rule-based advice** · Missing inputs stay missing, never zero.")

districts = fetch_districts()
district_map = {f"{d['name']} ({d['id']})": d for d in districts}

c1, c2, c3, c4 = st.columns(4)
selected_label = c1.selectbox("District", list(district_map.keys()), index=2)
district = district_map[selected_label]
res_opt = c2.selectbox("Linked Reservoir (optional)", ["(None)"] + SUPPORTED_RESERVOIRS)
ag_opt = c3.selectbox("Agricultural District?", ["Unknown", "Yes", "No"])
gw_opt = c4.selectbox("Groundwater Category", ["Unknown", "Safe", "Semi-Critical", "Critical", "Over-Exploited"])

params: dict = {"district_id": district["id"]}
if res_opt != "(None)":
    params["system_id"] = res_opt
if ag_opt != "Unknown":
    params["agricultural"] = ag_opt == "Yes"
if gw_opt != "Unknown":
    params["gw_category"] = gw_opt

if st.button("Generate Recommendations", type="primary"):
    try:
        res = api_request("GET", "/api/v1/recommendations", params=params)
        st.subheader("Context Used")
        ctx = res["context_used"]
        mcols = st.columns(4)
        mcols[0].metric("Rain Departure", fmt_val(ctx.get("rain_departure_pct"), "%", digits=1))
        mcols[1].metric("Drought (Experimental)", ctx.get("drought") or "Missing (N/A)")
        mcols[2].metric("Storage % (Observed Max)", fmt_val(ctx.get("storage_pct"), "%", digits=1))
        mcols[3].metric("Demand Change (TN)", fmt_val(ctx.get("demand_change_pct"), "%", digits=1))
        if ctx.get("missing_inputs"):
            st.caption(f"Missing inputs (kept as None, never zero): `{', '.join(ctx['missing_inputs'])}`")

        st.divider()
        st.subheader("Advice Cards (Rule-based advice)")
        for card in res["recommendations"]:
            sev = card["severity"]
            badge = {"critical": "🔴 CRITICAL", "warning": "🟠 WARNING", "info": "🔵 INFO"}.get(sev, sev.upper())
            with st.container(border=True):
                st.markdown(f"**{card['rule_id']}** · `{badge}` · *{card['label']}*")
                st.write(card["message"])
                st.caption(f"Condition: {card['condition']} · Triggers: `{card['triggers']}`")
    except APIError as exc:
        st.error(f"Failed to load recommendations ({exc.status_code}): {exc.message}")
