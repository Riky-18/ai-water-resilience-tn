"""Admin page — Append-only Security Audit Log (Admin role only)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIError, api_request, require_access

st.set_page_config(page_title="Admin Audit Log · Water Resilience", page_icon="🛡️", layout="wide")
require_access(("Admin",))

st.title("Admin · Security Audit Log")
st.caption("Read-only record of sign-ins, prediction requests, and access events. Passwords and tokens are never logged.")

c1, c2 = st.columns([2, 1])
limit = c1.slider("Number of recent entries", 10, 500, 100, step=10)
c2.write("")
c2.button("Refresh", type="primary")

try:
    rows = api_request("GET", "/api/v1/admin/audit", params={"limit": limit})
    if not rows:
        st.info("No activity has been recorded yet.")
    else:
        df = pd.DataFrame(rows)
        action_filter = st.selectbox("Filter by event type", ["All events"] + sorted(df["action"].unique().tolist()))
        if action_filter != "All events":
            df = df[df["action"] == action_filter]
        display_df = df.rename(
            columns={
                "created_at": "Time (UTC)",
                "user_id": "User ID",
                "action": "Event",
                "target": "Target",
                "result": "Outcome",
                "ip": "IP Address",
                "detail": "Note",
                "request_id": "Request ID",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)
except APIError as exc:
    st.error(f"Could not load audit log: {exc.message}")
