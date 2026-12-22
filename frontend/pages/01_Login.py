"""Login and public Registration page (General role only on register)."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIError, current_role, is_authenticated, login, logout, register, render_sidebar_session

st.set_page_config(page_title="Login · Water Resilience", page_icon="🔐", layout="centered")
render_sidebar_session()

st.title("Sign In / Register")
st.caption("Your session stays private in memory and is never placed in the browser URL.")

if is_authenticated():
    st.success(f"You are signed in as **{st.session_state.get('user_email')}** (role: **{current_role()}**).")
    if st.button("Sign out", type="primary"):
        logout()
        st.rerun()
    st.stop()

tab_login, tab_register = st.tabs(["Sign In", "Create General Account"])

with tab_login:
    with st.form("login_form"):
        email = st.text_input("Email address", placeholder="you@example.com")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", use_container_width=True, type="primary")
    if submitted:
        try:
            data = login(email.strip(), password)
            st.success(f"Welcome! Signed in with role **{data['role']}**. Select a page from the sidebar.")
            st.rerun()
        except APIError as exc:
            st.error(f"Could not sign in: {exc.message}")

with tab_register:
    st.info("Public sign-up creates a **General** account. Passwords must be at least 12 characters long.")
    with st.form("register_form"):
        reg_email = st.text_input("Email address", key="reg_email", placeholder="newuser@example.com")
        reg_password = st.text_input("Password (minimum 12 characters)", type="password", key="reg_pw")
        reg_confirm = st.text_input("Confirm password", type="password", key="reg_pw2")
        reg_submit = st.form_submit_button("Create Account", use_container_width=True, type="primary")
    if reg_submit:
        if reg_password != reg_confirm:
            st.error("Passwords do not match.")
        elif len(reg_password) < 12:
            st.error("Password must be at least 12 characters long.")
        else:
            try:
                user = register(reg_email.strip(), reg_password)
                st.success(f"Account created for **{user['email']}** (role: **{user['role']}**). You can now sign in.")
            except APIError as exc:
                st.error(f"Could not create account: {exc.message}")
