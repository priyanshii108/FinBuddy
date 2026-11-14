"""
account_ui.py - Account settings page and legal pages for FinBuddy.

Account page: profile & email verification, change password, signed-in devices,
download my data, and delete account.
"""

import json
import logging
import os
import re
import time
from typing import Callable, Optional

import streamlit as st

import auth
import db
import mailer

log = logging.getLogger("finbuddy.account")
LEGAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "legal")
LEGAL_PAGES = {"privacy": ("Privacy Policy", "privacy.md"), "terms": ("Terms of Use", "terms.md")}


# ---------------------------------------------------------
# Small helpers
# ---------------------------------------------------------
def describe_device(user_agent: str) -> str:
    ua = user_agent or ""
    browser = next((name for key, name in [("Edg/", "Edge"), ("OPR/", "Opera"), ("Firefox/", "Firefox"),
                                           ("Chrome/", "Chrome"), ("Safari/", "Safari")] if key in ua), "Browser")
    system = next((name for key, name in [("iPhone", "iPhone"), ("iPad", "iPad"), ("Android", "Android"),
                                          ("Windows", "Windows"), ("Mac OS X", "macOS"), ("Linux", "Linux")] if key in ua), "")
    return f"{browser} on {system}" if system else browser


def time_ago(ts: int) -> str:
    delta = max(0, int(time.time()) - int(ts))
    for unit, seconds in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if delta >= seconds:
            n = delta // seconds
            return f"{n} {unit}{'s' if n > 1 else ''} ago"
    return "just now"


def send_verification_email(user: dict, app_base_url: str) -> bool:
    token = auth.issue_email_verification(user)
    if not token:
        return False
    mailer.send_verification(user["email"], user.get("name") or "", f"{app_base_url}/?verify={token}",
                             auth.VERIFY_TTL_SECONDS // 3600)
    return True


# ---------------------------------------------------------
# Legal pages
# ---------------------------------------------------------
def render_legal(page: str) -> None:
    title, filename = LEGAL_PAGES[page]
    with open(os.path.join(LEGAL_DIR, filename), encoding="utf-8") as f:
        text = f.read()
    replacements = {
        "{{ORG_NAME}}": os.getenv("ORG_NAME", "FinBuddy"),
        "{{SUPPORT_EMAIL}}": os.getenv("SUPPORT_EMAIL", "support@example.com"),
        "{{APP_BASE_URL}}": os.getenv("APP_BASE_URL", "http://localhost:8501"),
        "{{LAST_UPDATED}}": os.getenv("LEGAL_LAST_UPDATED", "10 November 2026"),
    }
    for key, value in replacements.items():
        text = text.replace(key, value)
    st.button("Back to FinBuddy", icon=":material/arrow_back:", type="tertiary",
              on_click=lambda: st.query_params.clear())
    st.title(title)
    st.markdown(text.replace("$", "\\$"))


# ---------------------------------------------------------
# Account page
# ---------------------------------------------------------
def render_account_page(user_id: int, *, session_token: Optional[str], server_mode: bool, app_base_url: str,
                        sign_out: Callable[[str], None], refresh_user: Callable[[], None]) -> None:
    user = db.get_user(user_id)
    has_password = user.get("password_hash") is not None

    st.title("Account")
    st.markdown('<p class="page-sub">Manage your profile, security and data.</p>', unsafe_allow_html=True)
    if flash := st.session_state.pop("account_flash", None):
        st.success(flash)

    # ---- Profile ----
    with st.container(border=True):
        st.subheader("Profile")
        with st.form("profile_name_form", border=False):
            name = st.text_input("Full name", value=user.get("name") or "", max_chars=200)
            if st.form_submit_button("Save name"):
                db.update_name(user_id, name)
                refresh_user()
                st.session_state.account_flash = "Your name has been updated."
                st.rerun()
        st.text_input("Email", value=user["email"], disabled=True)
        if user.get("email_verified_at"):
            st.badge("Email verified", icon=":material/verified:", color="green")
        else:
            st.badge("Email not verified", icon=":material/error:", color="orange")
            if st.button("Resend verification email", key="acct_resend_verify"):
                if send_verification_email(user, app_base_url):
                    st.success("Verification email sent. Check your inbox and spam folder.")
                else:
                    st.warning("Please wait a while before requesting another verification email.")

    # ---- Password ----
    with st.container(border=True):
        st.subheader("Password")
        if not has_password:
            st.caption("You sign in with Google, so your password is managed by your Google account.")
        else:
            with st.form("change_password_form", border=False, clear_on_submit=True):
                current = st.text_input("Current password", type="password", autocomplete="current-password")
                new = st.text_input("New password", type="password", autocomplete="new-password",
                                    max_chars=auth.MAX_PASSWORD_LENGTH,
                                    help=f"At least {auth.MIN_PASSWORD_LENGTH} characters.")
                confirm = st.text_input("Confirm new password", type="password", autocomplete="new-password")
                submitted = st.form_submit_button("Change password", type="primary")
            if submitted:
                try:
                    if new != confirm:
                        raise auth.AuthError("New passwords do not match.")
                    auth.change_password(user_id, current, new, session_token)
                except auth.AuthError as e:
                    st.error(str(e))
                else:
                    log.info("password changed user_id=%s", user_id)
                    mailer.send_password_changed(user["email"], user.get("name") or "", app_base_url)
                    st.session_state.account_flash = "Password changed. Other devices have been signed out."
                    st.rerun()

    # ---- Devices ----
    with st.container(border=True):
        st.subheader("Signed-in devices")
        sessions = db.list_sessions(user_id) if server_mode else []
        if not sessions:
            st.caption("Device sessions are listed here for email sign-ins. Google sign-ins are managed by Google.")
        current_hash = db.hash_token(session_token) if session_token else None
        for s in sessions:
            this = s["token_hash"] == current_hash
            c1, c2 = st.columns([4, 1], vertical_alignment="center")
            c1.markdown(f"**{describe_device(s['user_agent'])}**{' · This device' if this else ''}  \n"
                        f":gray[Last active {time_ago(s['last_seen_at'])} · signed in {time_ago(s['created_at'])}]")
            if not this and c2.button("Sign out", key=f"revoke_{s['id']}", width="stretch"):
                db.revoke_session_by_id(user_id, s["id"])
                st.rerun()
        if sessions:
            b1, b2 = st.columns(2)
            if len(sessions) > 1 and b1.button("Sign out other devices", width="stretch"):
                db.revoke_other_sessions(user_id, session_token)
                st.session_state.account_flash = "All other devices have been signed out."
                st.rerun()
            if b2.button("Sign out everywhere", width="stretch"):
                db.revoke_all_sessions(user_id)
                log.info("signed out everywhere user_id=%s", user_id)
                sign_out("/")

    # ---- Data ----
    with st.container(border=True):
        st.subheader("Your data")
        st.caption("Download a copy of everything FinBuddy stores about you: account details, "
                   "budget figures and full chat history.")
        safe_email = re.sub(r"[^a-z0-9]+", "-", user["email"].lower()).strip("-")
        st.download_button(
            "Download my data (JSON)", icon=":material/download:",
            data=lambda: json.dumps(db.export_user_data(user_id), indent=2, ensure_ascii=False),
            file_name=f"finbuddy-data-{safe_email}.json", mime="application/json",
        )

    # ---- Danger zone ----
    with st.container(border=True):
        st.subheader("Delete account")
        st.caption("Permanently deletes your account, budget details and all chats. This cannot be undone.")
        with st.expander("Delete my account", icon=":material/delete_forever:"):
            with st.form("delete_account_form", border=False):
                password = st.text_input("Password", type="password", autocomplete="current-password") \
                    if has_password else None
                confirmation = st.text_input("Type DELETE to confirm")
                submitted = st.form_submit_button("Permanently delete account", type="primary")
            if submitted:
                try:
                    deleted = auth.delete_account(user_id, password, confirmation)
                except auth.AuthError as e:
                    st.error(str(e))
                else:
                    log.info("account deleted user_id=%s", user_id)
                    mailer.send_account_deleted(deleted["email"], deleted.get("name") or "")
                    sign_out("/?account_deleted=1")
