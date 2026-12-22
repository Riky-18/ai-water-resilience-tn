"""Login and public Registration page (General role only on register)."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIError, current_role, is_authenticated, login, logout, register, render_sidebar_session

st.set_page_config(page_title="Login · Water Resilience", page_icon="🔐", layout="centered")
render_sidebar_session()

st.title("Sign In / Register")
st.caption("Tokens are kept only in `st.session_state` (never in URLs).")

if is_authenticated():
    st.success(f"Currently signed in as **{st.session_state.get('user_email')}** (`{current_role()}`).")
    if st.button("Sign out"):
        logout()
        st.rerun()
    st.stop()

tab_login, tab_register = st.tabs(["Sign In", "Register (General Account)"])

with tab_login:
    with st.form("login_form"):
        email = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", use_container_width=True)
    if submitted:
        try:
            data = login(email.strip(), password)
            st.success(f"Signed in as `{data['role']}`. Select a page from the sidebar.")
            st.rerun()
        except APIError as exc:
            st.error(f"Sign-in failed ({exc.status_code}): {exc.message}")

with tab_register:
    st.info("Public registration always creates a **General** user account. Password must be at least 12 characters.")
    with st.form("register_form"):
        reg_email = st.text_input("Email", key="reg_email", placeholder="newuser@example.com")
        reg_password = st.text_input("Password (min 12 chars)", type="password", key="reg_pw")
        reg_confirm = st.text_input("Confirm password", type="password", key="reg_pw2")
        reg_submit = st.form_submit_button("Create Account", use_container_width=True)
    if reg_submit:
        if reg_password != reg_confirm:
            st.error("Passwords do not match.")
        elif len(reg_password) < 12:
            st.error("Password must be at least 12 characters long.")
        else:
            try:
                user = register(reg_email.strip(), reg_password)
                st.success(f"Account created for **{user['email']}** with role `{user['role']}`. You can now sign in.")
            except APIError as exc:
                st.error(f"Registration failed ({exc.status_code}): {exc.message}")
