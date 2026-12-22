"""Admin page — Append-only Security Audit Log (Admin role only)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import APIError, api_request, require_access

st.set_page_config(page_title="Admin Audit Log · Water Resilience", page_icon="🛡️", layout="wide")
require_access(("Admin",))

st.title("Admin · Security Audit Log")
limit = st.slider("Entries to fetch", 10, 500, 100, step=10)

if st.button("Refresh Audit Log", type="primary") or True:
    try:
        rows = api_request("GET", "/api/v1/admin/audit", params={"limit": limit})
        if not rows:
            st.info("No audit entries recorded yet.")
        else:
            df = pd.DataFrame(rows)
            action_filter = st.selectbox("Filter by action", ["(All)"] + sorted(df["action"].unique().tolist()))
            if action_filter != "(All)":
                df = df[df["action"] == action_filter]
            st.dataframe(df, use_container_width=True)
    except APIError as exc:
        st.error(f"Failed to load audit log ({exc.status_code}): {exc.message}")
