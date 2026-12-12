"""
streamlit_app.py - FinBuddy UI: Personal Finance Assistant with LLM Output Evaluation

Start the app with `streamlit run app.py` (the secure server wrapper), not this file directly.

A Streamlit application demonstrating:
- Educational financial guidance through any OpenAI-compatible API
- Deterministic Python-based financial math (budgeting, savings rate, 50/30/20 rule)
- Transparent LLM output evaluation (reference comparison, keyword overlap, numerical checks)
- User accounts (Google sign-in or email + password) with budgets and chats saved in SQLite
"""

import html
import json
import logging
import os
import re
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import account_ui
import auth
import chat_engine
import db
import guardrails
import mailer
from auth_routes import DEVICE_COOKIE, SESSION_COOKIE

log = logging.getLogger("finbuddy.auth")
from finance import analyze_budget, format_currency as _format_currency, format_percentage, FinanceValidationError
from evaluate import load_test_cases, run_evaluation_suite

try:
    from openai import (
        OpenAI,
        AuthenticationError,
        RateLimitError,
        NotFoundError,
        BadRequestError,
        APIConnectionError,
        InternalServerError,
        APIStatusError,
    )
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

# ---------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------
load_dotenv()
API_KEY_ENV = os.getenv("OPENAI_API_KEY", "").strip()
BASE_URL_ENV = os.getenv("OPENAI_BASE_URL", "").strip() or None

# Groq keys start with gsk_; default the endpoint if none is configured.
if API_KEY_ENV.startswith("gsk_") and BASE_URL_ENV is None:
    BASE_URL_ENV = "https://api.groq.com/openai/v1"

PROVIDERS = {
    "OpenAI": {
        "base_url": None,
        "models": ["gpt-4.1-mini", "gpt-4o-mini", "gpt-4o"],
    },
    "GitHub Models": {
        "base_url": "https://models.inference.ai.azure.com",
        "models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Groq": {
        # Groq retires models regularly; see https://console.groq.com/docs/models
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
    },
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": ["gemini-2.0-flash", "gemini-1.5-flash"],
    },
    "Custom endpoint": {
        "base_url": BASE_URL_ENV or "https://api.openai.com/v1",
        "models": [],
    },
}

_base_lower = (BASE_URL_ENV or "").lower()
if "groq.com" in _base_lower:
    DEFAULT_PROVIDER = "Groq"
elif "inference.ai.azure.com" in _base_lower:
    DEFAULT_PROVIDER = "GitHub Models"
elif "generativelanguage.googleapis.com" in _base_lower:
    DEFAULT_PROVIDER = "Google Gemini"
elif BASE_URL_ENV:
    DEFAULT_PROVIDER = "Custom endpoint"
else:
    DEFAULT_PROVIDER = "OpenAI"

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "").strip() or PROVIDERS[DEFAULT_PROVIDER]["models"][0]

SYSTEM_PROMPT = guardrails.SYSTEM_PROMPT  # strict finance-only scope

SUGGESTIONS = [
    ("Old vs new tax regime", "how to decide which suits my salary",
     "How do I decide between the old and new income tax regimes in India for a salaried employee?"),
    ("Start investing with a SIP", "how mutual fund SIPs work",
     "What is a SIP in mutual funds, and how should a beginner in India get started?"),
    ("Plan an emergency fund", "how much to keep and where in India",
     "How many months of expenses should be in an emergency fund in India, and where should I keep it?"),
    ("Review my budget", "using the figures from the Budget page",
     "Can you analyse my current monthly budget and give me constructive feedback based on the 50/30/20 rule?"),
]

EXPENSE_CATEGORIES = [
    "Rent & Housing",
    "Groceries & Household",
    "Electricity, Mobile & Internet",
    "Transport & Fuel",
    "Loan EMIs",
    "Insurance Premiums",
    "Dining & Entertainment",
    "Other",
]

VIEWS = ["Chat", "Budget", "Evaluation"]
VIEW_ICONS = {"Chat": ":material/chat:", "Budget": ":material/account_balance_wallet:",
              "Evaluation": ":material/fact_check:"}

# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------
st.session_state.setdefault("view", "Chat")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_prompt", None)
st.session_state.setdefault("evaluation_results", None)
st.session_state.setdefault("evaluation_summary", None)
st.session_state.setdefault("profile", None)  # loaded from the database after sign-in
st.session_state.setdefault("onboarding_prompted", False)
st.session_state.setdefault("user", None)       # {"id", "email", "name", "provider"}
st.session_state.setdefault("chat_id", None)
st.session_state.setdefault("guest", False)
st.session_state.setdefault("force_sign_in", False)


@st.cache_resource
def _init_database():
    db.init_db()
    return True


_init_database()


def _google_enabled() -> bool:
    """Google sign-in is offered only when [auth.google] is configured and Authlib is installed."""
    try:
        import authlib  # noqa: F401  (installed by streamlit[auth])
        cfg = st.secrets.get("auth", {})
        return bool(cfg.get("google", {}).get("client_id")) and bool(cfg.get("cookie_secret"))
    except Exception:
        return False


GOOGLE_ENABLED = _google_enabled()


def activate_user(user: dict, provider: str):
    """Switch the session to this user and load their saved data."""
    st.session_state.user = {"id": user["id"], "email": user["email"], "name": user.get("name"), "provider": provider,
                             "verified": bool(user.get("email_verified_at")) or provider == "google"}
    st.session_state.profile = db.get_profile(user["id"])
    st.session_state.messages = []
    st.session_state.chat_id = None
    st.session_state.pending_prompt = None
    st.session_state.onboarding_prompted = False
    st.session_state.guest = False
    st.session_state.force_sign_in = False
    st.session_state._recent_chats = None
    st.session_state._verify_checked_at = 0.0
    st.session_state.view = "Chat"


# Google identity (signed cookie managed by Streamlit) takes effect on every rerun.
if GOOGLE_ENABLED:
    try:
        if st.user.is_logged_in and st.user.get("email"):
            session_user = st.session_state.user
            if not session_user or session_user["email"] != db.normalize_email(st.user.get("email")):
                _g_user = db.get_or_create_oauth_user(st.user.get("email"), st.user.get("name"))
                db.mark_email_verified(_g_user["id"])  # Google has verified this address
                log.info("sign-in google user_id=%s", _g_user["id"])
                activate_user(_g_user, "google")
    except Exception:
        pass

# ---------------------------------------------------------
# Persistent email + password sessions (HttpOnly cookie set by auth_routes.py)
# ---------------------------------------------------------
SERVER_MODE = os.environ.get("FINBUDDY_SERVER") == "1"  # set by app.py
APP_BASE_URL = os.getenv("APP_BASE_URL", "http://localhost:8501").rstrip("/")
RESET_TOKEN = (st.query_params.get("reset") or "").strip()
VERIFY_TOKEN = (st.query_params.get("verify") or "").strip()
LEGAL_PAGE = st.query_params.get("page") if st.query_params.get("page") in account_ui.LEGAL_PAGES else None
EMBED_MODE = st.query_params.get("embed") == "1"
GUEST_PARAM = st.query_params.get("guest") == "1"
PUBLIC_CHAT_MODE = os.getenv("PUBLIC_CHAT_MODE", "").strip() == "1"


def client_ip():
    """Best-effort client IP for rate limiting (never used as the only security control)."""
    try:
        if os.getenv("TRUST_PROXY_HEADERS") == "1":
            forwarded = st.context.headers.get("X-Forwarded-For", "")
            if forwarded:
                return forwarded.split(",")[0].strip()
        return st.context.ip_address or "local"
    except Exception:
        return "local"


def _cookie(name: str):
    try:
        return st.context.cookies.get(name)
    except Exception:
        return None


def _clear_user():
    st.session_state.user = None
    st.session_state.profile = None
    st.session_state.messages = []
    st.session_state.chat_id = None
    st.session_state._recent_chats = None
    st.session_state._session_checked_at = 0.0
    st.session_state._session_token_checked = None


if SERVER_MODE and not st.session_state.get("signing_out"):
    _token = _cookie(SESSION_COOKIE)
    _current = st.session_state.user
    if _current is None or _current.get("provider") == "password":
        _now_ts = time.monotonic()
        _needs_check = (
            _current is None
            or not _token
            or _token != st.session_state.get("_session_token_checked")
            or (_now_ts - st.session_state.get("_session_checked_at", 0.0)) > 60.0
        )
        if _needs_check:
            _db_user = db.get_session_user(_token) if _token else None
            st.session_state._session_token_checked = _token
            st.session_state._session_checked_at = _now_ts
            if _db_user and (_current is None or _current["id"] != _db_user["id"]):
                activate_user(_db_user, "password")
            elif _db_user is None and _current is not None:
                _clear_user()  # session expired, revoked (password reset) or signed out elsewhere

USER = st.session_state.user
if USER is None and not RESET_TOKEN and not VERIFY_TOKEN and not LEGAL_PAGE:
    if EMBED_MODE or ((GUEST_PARAM or PUBLIC_CHAT_MODE) and not st.session_state.get("force_sign_in")):
        st.session_state.guest = True
IS_GUEST = USER is None and bool(st.session_state.get("guest"))
if EMBED_MODE:
    st.session_state.view = "Chat"

# ---------------------------------------------------------
# Page configuration and styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="FinBuddy",
    page_icon=":material/currency_rupee:",
    layout="centered" if (
        (USER is None and not IS_GUEST) or EMBED_MODE or RESET_TOKEN or LEGAL_PAGE
        or st.session_state.view in ("Chat", "Account")
    ) else "wide",
    initial_sidebar_state="collapsed" if (USER is None and not IS_GUEST) or EMBED_MODE else "expanded",
)

st.markdown("""
<style>
    [data-testid="stDecoration"], footer { display: none; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 2.5rem; padding-bottom: 6rem; }

    h1, h2, h3 { letter-spacing: -0.01em; font-weight: 600 !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] { border-right: 1px solid #ECECEE; }
    .brand { display: flex; align-items: center; gap: 10px; margin: 0 0 4px 0; }
    .brand-mark {
        width: 30px; height: 30px; border-radius: 8px; background: #1F2937; color: #fff;
        display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: 15px;
    }
    .brand-name { font-size: 1.05rem; font-weight: 600; color: #111827; }
    .side-label {
        font-size: 0.72rem; font-weight: 600; color: #6B7280; text-transform: uppercase;
        letter-spacing: 0.06em; margin: 14px 0 6px 0;
    }
    .status-row { display: flex; align-items: center; gap: 8px; font-size: 0.82rem; color: #4B5563; }
    .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

    /* Welcome screen */
    .welcome { text-align: center; margin: 9vh 0 2rem 0; }
    .welcome h1 { font-size: 2rem; margin-bottom: 0.35rem; color: #111827; }
    .welcome p { color: #6B7280; font-size: 1rem; }

    /* Suggestion cards (secondary buttons in the main area) */
    .st-key-suggestions [data-testid="stBaseButton-secondary"] {
        text-align: left; justify-content: flex-start; min-height: 64px;
        border: 1px solid #E5E7EB; background: #fff; box-shadow: none; padding: 10px 16px;
    }
    .st-key-suggestions button > div,
    .st-key-suggestions button [data-testid="stMarkdownContainer"] { justify-content: flex-start; text-align: left; width: 100%; }
    .st-key-suggestions button p { text-align: left; }
    .st-key-suggestions [data-testid="stBaseButton-secondary"]:hover {
        background: #F7F7F8; border-color: #D1D5DB; color: #111827;
    }

    /* Chat messages: assistant plain, user as a right-aligned bubble */
    [data-testid="stChatMessage"] { background: transparent; padding: 0.75rem 0; }
    [data-testid="stChatMessage"]:has(.user-msg) { flex-direction: row-reverse; }
    [data-testid="stChatMessage"]:has(.user-msg) [data-testid="stChatMessageContent"] {
        background: #F3F4F6; border-radius: 18px; padding: 0.6rem 1rem;
        max-width: 80%; margin-left: auto; flex-grow: 0;
    }
    [data-testid="stChatMessage"]:has(.user-msg) [data-testid="stChatMessageContent"] p:last-child {
        margin-bottom: 0;
    }
    /* Streamlit pulls markdown up by -1rem to cancel the paragraph margin removed above. */
    [data-testid="stChatMessage"]:has(.user-msg) [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
    .user-msg { display: none; }
    /* The marker's own element wrapper would otherwise add an empty row above the text. */
    [data-testid="stElementContainer"]:has(.user-msg) { display: none; }

    /* Chat input */
    [data-testid="stChatInput"] { border-radius: 16px; }
    .input-note { text-align: center; color: #9CA3AF; font-size: 0.75rem; }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #fff; border: 1px solid #E5E7EB; border-radius: 10px; padding: 14px 16px;
    }
    [data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 600; }
    [data-testid="stMetricLabel"] p {
        font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; color: #6B7280;
    }
    .snapshot { border: 1px solid #E5E7EB; border-radius: 10px; background: #fff; padding: 4px 12px; }
    .snapshot div { display: flex; justify-content: space-between; font-size: 0.85rem; padding: 6px 0; }
    .snapshot div + div { border-top: 1px solid #F1F1F3; }
    .snapshot span { color: #6B7280; }
    .snapshot b { color: #111827; font-weight: 600; }

    /* Sidebar navigation: left-aligned */
    section[data-testid="stSidebar"] .stButton button { justify-content: flex-start; padding-left: 12px; }
    section[data-testid="stSidebar"] .stButton button > div { justify-content: flex-start; }

    .page-sub { color: #6B7280; margin-top: -0.5rem; margin-bottom: 1.5rem; }
    .st-key-recent_chats { gap: 0.15rem; }
    .st-key-recent_chats button { min-height: 2.1rem; padding-top: 0.2rem; padding-bottom: 0.2rem; }
    .st-key-recent_chats button p {
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 230px; font-size: 0.88rem;
    }
    .auth-head { text-align: center; margin: 8vh 0 1.5rem 0; }
    .auth-head .brand-mark { width: 44px; height: 44px; font-size: 22px; border-radius: 12px; margin: 0 auto 14px auto; }
    .auth-head h1 { font-size: 1.7rem; margin: 0 0 0.3rem 0; }
    .auth-head p { color: #6B7280; }
    .or-divider { display: flex; align-items: center; gap: 12px; color: #9CA3AF; font-size: 0.8rem; margin: 6px 0; }
    .or-divider::before, .or-divider::after { content: ""; flex: 1; border-top: 1px solid #E5E7EB; }
    .account { font-size: 0.82rem; color: #4B5563; line-height: 1.35; margin: 4px 0 6px 0; overflow-wrap: anywhere; }
    .account b { color: #111827; font-weight: 600; }
    .badge { padding: 2px 10px; border-radius: 999px; font-weight: 600; font-size: 0.78rem; }
    .badge-pass { background: #ECFDF5; color: #047857; }
    .badge-fail { background: #FEF2F2; color: #B91C1C; }
    .embed-bar {
        display: flex; align-items: center; justify-content: space-between;
        padding-bottom: 0.75rem; margin-bottom: 0.5rem; border-bottom: 1px solid #E5E7EB;
    }
    .embed-sub { font-size: 0.78rem; color: #6B7280; }
</style>
""", unsafe_allow_html=True)

if EMBED_MODE:
    st.markdown("""
    <style>
        section[data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
        .block-container { padding-top: 1rem; padding-bottom: 4.5rem; }
        .welcome { margin: 3vh 0 1.25rem 0; }
        .welcome h1 { font-size: 1.5rem; }
    </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def format_currency(amount: float) -> str:
    """Whole-rupee display with Indian grouping, e.g. ₹1,25,000."""
    return _format_currency(round(amount), decimals=0)


def fmt_money(value) -> str:
    return "NA" if value is None else format_currency(value)


def fmt_pct(value) -> str:
    return "NA" if value is None else format_percentage(value)


def fmt_months(value) -> str:
    return "NA" if value is None else f"{value:.1f} months"


def profile_form(form_key: str, allow_skip: bool = False):
    """Form to collect or edit the user's income, savings and monthly expenses."""
    prof = st.session_state.profile or {}
    exp = prof.get("expenses", {})
    with st.form(form_key, border=False):
        c1, c2 = st.columns(2)
        income = c1.number_input(
            "Monthly in-hand income (₹) *", min_value=0.0, step=1000.0, format="%.0f",
            value=prof.get("income"), placeholder="e.g. 50000", key=f"{form_key}_income",
        )
        savings = c2.number_input(
            "Current savings (₹)", min_value=0.0, step=1000.0, format="%.0f",
            value=prof.get("savings"), placeholder="e.g. 100000", key=f"{form_key}_savings",
            help="Money in savings accounts, FDs and liquid funds that you could use in an emergency.",
        )
        st.markdown("**Monthly expenses (₹)**")
        st.caption("Leave a field blank if it does not apply to you.")
        cols = st.columns(2)
        new_exp = {}
        for i, cat in enumerate(EXPENSE_CATEGORIES):
            new_exp[cat] = cols[i % 2].number_input(
                cat, min_value=0.0, step=500.0, format="%.0f", value=exp.get(cat),
                placeholder="NA", key=f"{form_key}_{cat}",
            )
        b1, b2 = st.columns(2) if allow_skip else (st.container(), None)
        saved = b1.form_submit_button("Save details", type="primary", width="stretch")
        skipped = b2.form_submit_button("Skip for now", width="stretch") if allow_skip else False

    if skipped:
        st.rerun()
    if saved:
        if income is None:
            st.error("Please enter your monthly in-hand income.")
            return
        expenses = {k: v for k, v in new_exp.items() if v is not None}
        if not IS_GUEST:
            db.save_profile(st.session_state.user["id"], income, savings, expenses)
        st.session_state.profile = {"income": income, "savings": savings, "expenses": expenses}
        st.toast("Your details have been saved.", icon=":material/check_circle:")
        st.rerun()


@st.dialog("Welcome to FinBuddy", width="medium", icon=":material/waving_hand:")
def onboarding_dialog():
    st.markdown(
        "Tell me a little about your finances so I can personalise my guidance. "
        "Only income is required; you can update these details at any time from the **Budget** page."
    )
    st.caption("Your details are saved to your FinBuddy account so they are here next time you sign in.")
    profile_form("onboarding_form", allow_skip=True)


def md_safe(text: str) -> str:
    """Escape dollar signs and replace raw <br> tags so Markdown tables render cleanly."""
    cleaned = re.sub(r"<br\s*/?>", " ", text or "", flags=re.IGNORECASE)
    return re.sub(r"(?<!\\)\$", r"\\$", cleaned)


def new_chat():
    st.session_state.messages = []
    st.session_state.chat_id = None
    st.session_state.pending_prompt = None
    st.session_state.view = "Chat"


def open_chat(chat_id: int):
    st.session_state.chat_id = chat_id
    st.session_state.messages = db.get_messages(st.session_state.user["id"], chat_id)
    st.session_state.pending_prompt = None
    st.session_state.view = "Chat"


def delete_current_chat():
    if not IS_GUEST and st.session_state.chat_id:
        db.delete_chat(st.session_state.user["id"], st.session_state.chat_id)
        st.session_state._recent_chats = None
    new_chat()


def sign_out(target: str = "/"):
    provider = (st.session_state.user or {}).get("provider")
    token = _cookie(SESSION_COOKIE)
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    if provider == "google":
        st.logout()  # clears Streamlit's identity cookie and starts a new session
    if SERVER_MODE and token:
        db.revoke_session(token)  # the session is dead server-side even if the browser keeps the cookie
        st.session_state.signing_out = target
    elif target != "/":
        st.query_params.from_dict(dict(p.split("=") for p in target.lstrip("/?").split("&") if "=" in p))
    st.rerun()


def finish_password_sign_in(user: dict):
    """Hand the verified sign-in to /auth/complete, which sets the HttpOnly session cookie."""
    if SERVER_MODE:
        ticket = auth.issue_login_ticket(user["id"], _cookie(DEVICE_COOKIE))
        st.session_state.redirect_to = f"/auth/complete?ticket={ticket}"
    else:
        activate_user(user, "password")
    st.rerun()


def _auth_header(title: str, subtitle: str):
    st.markdown(
        f'<div class="auth-head"><div class="brand-mark">₹</div><h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def render_redirect(target: str, title: str):
    _auth_header(title, "Please wait a moment…")
    st.html(f"<script>window.location.replace({json.dumps(target)});</script>", unsafe_allow_javascript=True)


def render_signing_out(target: str):
    target = target if isinstance(target, str) and target.startswith("/") else "/"
    _auth_header("Signing you out…", "Please wait a moment…")
    st.html(
        "<script>fetch('/auth/logout', {method: 'POST', credentials: 'same-origin'})"
        f".finally(() => window.location.replace({json.dumps(target)}));</script>",
        unsafe_allow_javascript=True,
    )


def render_reset_password(token: str):
    _auth_header("Choose a new password", "Set a new password for your FinBuddy account.")

    def back_to_sign_in():
        st.query_params.clear()
        st.session_state.auth_view = "main"

    with st.container(border=True):
        if not db.get_valid_reset(token):
            st.error("This reset link is invalid or has expired. Reset links work once and last 30 minutes.")
            st.button("Back to sign in", type="primary", width="stretch", on_click=back_to_sign_in)
            return
        with st.form("reset_form", border=False):
            new = st.text_input("New password", type="password", autocomplete="new-password",
                                help=f"At least {auth.MIN_PASSWORD_LENGTH} characters.")
            confirm = st.text_input("Confirm new password", type="password", autocomplete="new-password")
            submitted = st.form_submit_button("Update password", type="primary", width="stretch")
        if submitted:
            try:
                if new != confirm:
                    raise auth.AuthError("Passwords do not match.")
                _reset_user = auth.reset_password(token, new)
                log.info("password reset completed user_id=%s", _reset_user["id"])
                mailer.send_password_changed(_reset_user["email"], _reset_user.get("name") or "", APP_BASE_URL)
            except auth.AuthError as e:
                st.error(str(e))
            else:
                back_to_sign_in()
                _clear_user()
                st.session_state.flash = "Your password has been updated and all devices were signed out. Please sign in."
                st.rerun()
        st.button("Cancel", type="tertiary", on_click=back_to_sign_in)


def render_forgot_password():
    _auth_header("Reset your password", "Enter your account email and we'll send you a reset link.")
    with st.container(border=True):
        with st.form("forgot_form", border=False):
            email = st.text_input("Email", type="email", autocomplete="email")
            submitted = st.form_submit_button("Send reset link", type="primary", width="stretch")
        if submitted:
            try:
                clean_email = db.normalize_email(email)
                if clean_email:
                    last_email, last_ts = st.session_state.get("_last_reset_sent", ("", 0.0))
                    # Avoid invalidating the first link if the user double-clicks during lag.
                    if clean_email != last_email or (time.monotonic() - last_ts) > 45.0:
                        result = auth.request_password_reset(clean_email, ip=client_ip())
                        if result:
                            user, token = result
                            log.info("password reset requested user_id=%s", user["id"])
                            mailer.send_password_reset(user["email"], user.get("name") or "",
                                                       f"{APP_BASE_URL}/?reset={token}", auth.RESET_TTL_SECONDS // 60)
                        st.session_state._last_reset_sent = (clean_email, time.monotonic())
            except auth.AuthError as e:
                st.error(str(e))
                return
            # Same message whether or not the account exists, so emails can't be discovered.
            st.success("If an account exists for that email, a reset link is on its way. "
                       f"It expires in {auth.RESET_TTL_SECONDS // 60} minutes. Check your spam folder too.")
            if not mailer.email_configured() and not mailer.is_production():
                st.info("Email sending isn't set up on this server yet, so the reset link was printed in the "
                        "terminal running FinBuddy instead of being emailed. See “Send password-reset emails” "
                        "in the README to enable email.", icon=":material/info:")
        st.button("Back to sign in", type="tertiary", icon=":material/arrow_back:",
                  on_click=lambda: st.session_state.update(auth_view="main"))


def render_sign_in():
    if st.session_state.get("auth_view") == "forgot":
        render_forgot_password()
        return

    _auth_header("Welcome to FinBuddy", "Sign in to save your budget and conversations.")
    if flash := st.session_state.pop("flash", None):
        st.success(flash)
    if flash_error := st.session_state.pop("flash_error", None):
        st.error(flash_error)
    if st.query_params.get("account_deleted") == "1":
        st.success("Your account and all of its data have been permanently deleted.")
        del st.query_params["account_deleted"]
    if st.query_params.get("auth_error") == "link_expired":
        st.warning("That sign-in attempt expired. Please sign in again.")
        del st.query_params["auth_error"]

    with st.container(border=True):
        if GOOGLE_ENABLED:
            if st.button("Continue with Google", icon=":material/login:", width="stretch", key="google_login"):
                st.login("google")
            st.markdown('<div class="or-divider">or use email</div>', unsafe_allow_html=True)

        mode = st.segmented_control(
            "Account action", ["Sign in", "Create account"], default="Sign in",
            label_visibility="collapsed", key="auth_mode", width="stretch",
        ) or "Sign in"
        creating = mode == "Create account"
        with st.form(f"auth_form_{'signup' if creating else 'signin'}", border=False):
            name = st.text_input("Full name", autocomplete="name", max_chars=200) if creating else ""
            email = st.text_input("Email", type="email", autocomplete="email", max_chars=320)
            password = st.text_input(
                "Password", type="password", max_chars=auth.MAX_PASSWORD_LENGTH,
                autocomplete="new-password" if creating else "current-password",
                help=f"At least {auth.MIN_PASSWORD_LENGTH} characters." if creating else None,
            )
            confirm = st.text_input("Confirm password", type="password", autocomplete="new-password",
                                    max_chars=auth.MAX_PASSWORD_LENGTH) if creating else None
            consent = st.checkbox(
                "I am 18 or older and agree to the [Terms of Use](/?page=terms) and [Privacy Policy](/?page=privacy)."
            ) if creating else True
            submitted = st.form_submit_button(mode, type="primary", width="stretch")

        if submitted:
            try:
                if creating:
                    if password != confirm:
                        raise auth.AuthError("Passwords do not match.")
                    if not consent:
                        raise auth.AuthError("Please accept the Terms of Use and Privacy Policy to create an account.")
                    user = auth.register(email, password, name, ip=client_ip())
                    log.info("sign-up user_id=%s", user["id"])
                    account_ui.send_verification_email(user, APP_BASE_URL)
                else:
                    user = auth.authenticate(email, password, ip=client_ip())
                    log.info("sign-in password user_id=%s", user["id"])
                finish_password_sign_in(user)
            except auth.AuthError as e:
                if not creating:
                    log.warning("sign-in failed reason=%s", "locked" if "Too many" in str(e) else "credentials")
                st.error(str(e))

        if not creating:
            st.button("Forgot password?", type="tertiary", key="forgot_link",
                      on_click=lambda: st.session_state.update(auth_view="forgot"))

    st.markdown('<div class="or-divider">or</div>', unsafe_allow_html=True)
    if st.button("Continue as guest — chat without signing in", icon=":material/chat:",
                 width="stretch", key="guest_continue"):
        st.session_state.guest = True
        st.session_state.force_sign_in = False
        st.session_state.onboarding_prompted = True
        st.session_state.view = "Chat"
        st.rerun()

    if not GOOGLE_ENABLED:
        st.caption("Google sign-in is not configured on this server. See the README to enable it.")
    if not SERVER_MODE:
        st.caption("Started without the secure server, so you'll need to sign in again after a refresh. "
                   "Use `streamlit run app.py` to stay signed in.")
    st.caption("FinBuddy provides educational information only. It is not a SEBI-registered adviser.  \n"
               "[Privacy Policy](/?page=privacy) · [Terms of Use](/?page=terms)")


def queue_prompt(text: str):
    st.session_state.pending_prompt = text
    st.session_state.view = "Chat"


def generate_offline_response(user_query: str, budget_ctx: dict = None) -> str:
    """Structured educational guidance for India, generated locally without API calls."""
    q = user_query.lower()

    if "analyse" in q or "analyze" in q or "my budget" in q:
        if not budget_ctx:
            return ("I don't have your figures yet. Please select **Add your details** in the sidebar "
                    "or open the **Budget** page so I can review your budget.")
        bal = budget_ctx["remaining_balance"]
        rate = budget_ctx["savings_rate_pct"]
        resp = (
            "#### Budget review\n\n"
            "| Item | Value |\n|---|---|\n"
            f"| Monthly in-hand income | {format_currency(budget_ctx['income'])} |\n"
            f"| Total expenses | {format_currency(budget_ctx['total_expenses'])} |\n"
            f"| Remaining balance | {format_currency(bal)} |\n"
            f"| Savings rate | {format_percentage(rate)} |\n"
            f"| Current savings | {fmt_money(budget_ctx.get('savings'))} |\n"
            f"| Emergency cover | {fmt_months(budget_ctx.get('emergency_months'))} |\n"
            f"| Status | {budget_ctx['status']} |\n\n"
        )
        if bal > 0:
            resp += (
                f"You have a monthly surplus of **{format_currency(bal)}** "
                f"({format_percentage(rate)} savings rate). A common order of priorities:\n\n"
                "1. Build an emergency fund of 3–6 months of expenses in a savings account, sweep-in FD or liquid fund.\n"
                "2. Ensure adequate term life and health insurance cover.\n"
                "3. Prepay high-interest debt such as credit card dues or personal loans.\n"
                "4. Invest the rest for long-term goals, for example through SIPs, PPF or NPS."
            )
        else:
            resp += (
                f"Your expenses exceed your income by **{format_currency(abs(bal))}**. "
                "Review discretionary categories such as dining, shopping and subscriptions first, "
                "and avoid funding the gap with credit cards or personal loans."
            )
        return resp

    if "regime" in q or "tax" in q or "80c" in q:
        return (
            "#### Old vs new income tax regime\n\n"
            "- **New regime (default):** lower slab rates and a higher rebate, but most deductions and "
            "exemptions are not available. It usually suits people with few deductions.\n"
            "- **Old regime:** higher slab rates, but allows deductions such as investments in PPF, ELSS and EPF "
            "(the 80C-type deductions, up to ₹1.5 lakh), health insurance premiums, home loan interest and HRA.\n\n"
            "**How to decide:** add up the deductions you genuinely claim. Calculate your tax under both regimes "
            "with the calculator on incometax.gov.in and choose the lower figure. Salaried employees can usually "
            "choose afresh each year when filing their return.\n\n"
            "*Slabs and limits change with each Union Budget, so always check the current figures.*"
        )
    if "50/30/20" in q or "budget rule" in q:
        return (
            "#### The 50/30/20 budgeting rule\n\n"
            "A guideline for dividing your monthly in-hand salary:\n\n"
            "- **50% — Needs:** rent, groceries, electricity, mobile and internet, commuting, loan EMIs, insurance premiums.\n"
            "- **30% — Wants:** dining out, OTT subscriptions, shopping, travel.\n"
            "- **20% — Savings and investments:** emergency fund, SIPs, PPF, NPS, extra loan prepayments.\n\n"
            "In metro cities rent alone can take a large share of income, so needs may reach 60%; reduce wants accordingly."
        )
    if "emergency" in q:
        return (
            "#### Emergency fund essentials\n\n"
            "- **Target size:** 3 to 6 months of essential expenses, including EMIs (6–12 months for self-employed "
            "or single-income households).\n"
            "- **Where to keep it:** a savings account, a sweep-in fixed deposit, or a liquid mutual fund — "
            "money you can access within a day.\n"
            "- **What to avoid:** equity funds, long lock-in products such as PPF, or tax-saving FDs.\n"
            "- **When to use it:** genuine emergencies such as job loss, medical bills or urgent repairs. "
            "Health insurance should cover hospitalisation so the fund is not drained."
        )
    if "sip" in q or "mutual fund" in q or "invest" in q:
        return (
            "#### Systematic Investment Plans (SIPs)\n\n"
            "A SIP invests a fixed amount in a mutual fund at regular intervals, usually monthly, through an "
            "auto-debit from your bank account.\n\n"
            "- **Rupee cost averaging:** you buy more units when prices are low and fewer when they are high.\n"
            "- **Discipline:** investing happens automatically, before the money can be spent.\n"
            "- **Getting started:** complete KYC, choose a diversified index or flexi-cap fund for long-term goals, "
            "prefer *direct* plans for lower expense ratios, and start with an amount you can sustain — even ₹500.\n\n"
            "Mutual fund investments are subject to market risk; equity funds suit goals at least 5 years away."
        )
    if "ppf" in q or "nps" in q or "epf" in q:
        return (
            "#### Government-backed savings schemes\n\n"
            "- **PPF:** 15-year lock-in, deposits up to ₹1.5 lakh a year, interest and maturity are tax-free.\n"
            "- **EPF / VPF:** retirement savings deducted from salary, with an employer contribution.\n"
            "- **NPS:** a market-linked pension scheme regulated by PFRDA, with partial withdrawal limits until age 60.\n\n"
            "Interest rates on small savings schemes are revised quarterly by the government."
        )
    if "avalanche" in q or "snowball" in q or "debt" in q or "loan" in q or "credit card" in q:
        return (
            "#### Debt repayment: snowball vs. avalanche\n\n"
            "**Snowball method.** Pay minimums on all debts and direct extra cash to the "
            "*smallest balance* first. Provides quick wins that build momentum.\n\n"
            "**Avalanche method.** Pay minimums on all debts and direct extra cash to the "
            "*highest interest rate* first — usually credit card dues (often 36–42% a year), then personal loans. "
            "Minimises total interest paid.\n\n"
            "Always pay credit card bills in full; paying only the minimum due attracts heavy interest "
            "and can lower your CIBIL score."
        )
    if "save" in q or "saving" in q:
        return (
            "#### How to save consistently\n\n"
            "1. **Follow a budget framework** such as 50/30/20.\n"
            "2. **Build an emergency fund** of 3–6 months of expenses.\n"
            "3. **Pay yourself first** with an auto-debit SIP or recurring deposit on salary day.\n"
            "4. **Audit recurring costs** such as unused OTT subscriptions, memberships and food-delivery spending."
        )
    return (
        "Healthy financial management starts with tracking cash flow, maintaining a budget, "
        "and distinguishing needs from wants.\n\n"
        "You can ask me about budgeting, emergency funds, SIPs and mutual funds, PPF and NPS, "
        "the old and new tax regimes, or loan repayment — or enter your figures on the **Budget** page for a personal review.\n\n"
        "*Offline demo mode is active, so responses are limited to common topics.*"
    )


def friendly_api_error(e: Exception, model: str) -> str:
    if isinstance(e, AuthenticationError):
        if "api.responses.write" in str(getattr(e, "message", e)):
            return ("Your API key lacks the `api.responses.write` permission. Create a key with full "
                    "permissions, or enable offline demo mode in Settings.")
        return "Authentication failed. Please verify `OPENAI_API_KEY` in your `.env` file."
    if isinstance(e, RateLimitError):
        s = str(e).lower()
        if "credit" in s or "quota" in s:
            return ("Your API account has no remaining credits. Add credits with your provider, "
                    "or enable offline demo mode in Settings.")
        return "Rate limit reached. Please wait a moment and try again."
    if isinstance(e, NotFoundError):
        return f"The model `{model}` was not found or is not available for this key. Select another model in Settings."
    if isinstance(e, BadRequestError):
        return f"The request was rejected: {getattr(e, 'message', str(e))}"
    if isinstance(e, APIConnectionError):
        return "Unable to reach the API server. Please check your internet connection."
    if isinstance(e, InternalServerError):
        return "The API service is temporarily unavailable. Please try again shortly."
    if isinstance(e, APIStatusError):
        return f"The API returned an error (status {e.status_code})."
    return f"Unexpected error: {type(e).__name__}."


# ---------------------------------------------------------
# Sign-in gate
# ---------------------------------------------------------
if target := st.session_state.get("redirect_to"):
    render_redirect(target, "Signing you in…")
    st.stop()
if st.session_state.get("signing_out"):
    render_signing_out(st.session_state.signing_out)
    st.stop()
if LEGAL_PAGE:
    account_ui.render_legal(LEGAL_PAGE)
    st.stop()
if VERIFY_TOKEN:
    try:
        _verified = auth.verify_email(VERIFY_TOKEN)
        log.info("email verified user_id=%s", _verified["id"])
        st.session_state.flash = "Thank you — your email address has been verified."
        if USER and USER["id"] == _verified["id"]:
            USER["verified"] = True
    except auth.AuthError as e:
        st.session_state.flash_error = str(e)
    del st.query_params["verify"]
if RESET_TOKEN:
    render_reset_password(RESET_TOKEN)
    st.stop()
if USER is None and not IS_GUEST:
    render_sign_in()
    st.stop()

# ---------------------------------------------------------
# Budget calculation (shared by every view)
# ---------------------------------------------------------
profile = st.session_state.profile
analysis, budget_error = None, None
current_savings = emergency_months = None
if profile:
    try:
        analysis = analyze_budget(profile["income"], profile["expenses"])
    except FinanceValidationError as e:
        budget_error = str(e)
    current_savings = profile.get("savings")
    if analysis and current_savings is not None and analysis["total_expenses"] > 0:
        emergency_months = round(current_savings / analysis["total_expenses"], 1)


# ---------------------------------------------------------
# Sidebar (hidden in compact ?embed=1 widget mode)
# ---------------------------------------------------------
offline_mode = False
active_base_url = PROVIDERS[DEFAULT_PROVIDER]["base_url"]
selected_model = DEFAULT_MODEL
inject_budget = True

if not EMBED_MODE:
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-mark">₹</div><div class="brand-name">FinBuddy</div></div>',
            unsafe_allow_html=True,
        )
        st.button("New chat", icon=":material/edit_square:", width="stretch", on_click=new_chat)

        st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
        for v in VIEWS:
            st.button(
                v, icon=VIEW_ICONS[v], width="stretch",
                type="primary" if st.session_state.view == v else "tertiary",
                on_click=lambda v=v: st.session_state.update(view=v),
                key=f"nav_{v}",
            )

        if IS_GUEST:
            recent = []
        else:
            if st.session_state.get("_recent_chats") is None:
                st.session_state._recent_chats = db.list_chats(USER["id"], limit=15)
            recent = st.session_state._recent_chats
        if recent:
            st.markdown('<div class="side-label">Recent chats</div>', unsafe_allow_html=True)
            with st.container(key="recent_chats"):
                for c in recent:
                    active = c["id"] == st.session_state.chat_id and st.session_state.view == "Chat"
                    st.button(md_safe(c["title"]), key=f"chat_{c['id']}", width="stretch", help=None,
                              type="secondary" if active else "tertiary", on_click=open_chat, args=(c["id"],))
            if st.session_state.chat_id:
                st.button("Delete current chat", icon=":material/delete:", type="tertiary",
                          key="delete_chat", on_click=delete_current_chat)
        elif IS_GUEST and st.session_state.messages:
            st.button("Clear current chat", icon=":material/delete:", type="tertiary",
                      key="delete_guest_chat", on_click=delete_current_chat)

        a = analysis or {}
        st.markdown('<div class="side-label">Monthly snapshot</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="snapshot">'
            f'<div><span>Income</span><b>{fmt_money(a.get("income"))}</b></div>'
            f'<div><span>Expenses</span><b>{fmt_money(a.get("total_expenses"))}</b></div>'
            f'<div><span>Balance</span><b>{fmt_money(a.get("remaining_balance"))}</b></div>'
            f'<div><span>Savings rate</span><b>{fmt_pct(a.get("savings_rate_pct"))}</b></div>'
            f'<div><span>Current savings</span><b>{fmt_money(current_savings)}</b></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if profile is None:
            st.button("Add your details", icon=":material/person_add:", width="stretch", key="sidebar_add_details",
                      on_click=lambda: st.session_state.update(open_details_dialog=True))

        st.markdown('<div class="side-label">Settings</div>', unsafe_allow_html=True)
        with st.expander("Model & data", icon=":material/tune:"):
            offline_mode = st.toggle(
                "Offline demo mode", value=False,
                help="Generate local responses without calling an API.",
            )
            if offline_mode:
                active_base_url, selected_model = None, "offline-demo"
            else:
                provider = st.selectbox("Provider", list(PROVIDERS), index=list(PROVIDERS).index(DEFAULT_PROVIDER))
                if provider == "Custom endpoint":
                    active_base_url = st.text_input("Base URL", value=PROVIDERS[provider]["base_url"])
                else:
                    active_base_url = PROVIDERS[provider]["base_url"]
                models = list(dict.fromkeys(
                    ([DEFAULT_MODEL] if provider == DEFAULT_PROVIDER else []) + PROVIDERS[provider]["models"]
                )) or [DEFAULT_MODEL]
                selected_model = st.selectbox("Model", models)
            inject_budget = st.toggle(
                "Share budget with assistant", value=True,
                help="Include your budget figures in the assistant's context.",
            )

        if offline_mode:
            dot, label = "#9CA3AF", "Offline demo"
        elif API_KEY_ENV and OPENAI_AVAILABLE:
            dot, label = "#10B981", f"Connected · {selected_model}"
        else:
            dot, label = "#EF4444", "API key missing"
        st.markdown(
            f'<div class="status-row"><span class="dot" style="background:{dot}"></span>{label}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="side-label">Account</div>', unsafe_allow_html=True)
        if IS_GUEST:
            st.markdown(
                '<div class="account"><b>Guest session</b><br>'
                "Temporary in this browser — sign in to save chats &amp; budget.</div>",
                unsafe_allow_html=True,
            )
            if st.button("Sign in / Create account", icon=":material/login:", width="stretch", key="guest_sign_in"):
                st.session_state.guest = False
                st.session_state.force_sign_in = True
                if "guest" in st.query_params:
                    del st.query_params["guest"]
                st.rerun()
        else:
            via = "Google" if USER["provider"] == "google" else "email"
            st.markdown(
                f'<div class="account"><b>{html.escape(USER.get("name") or USER["email"].split("@")[0])}</b><br>'
                f'{html.escape(USER["email"])} · {via}</div>',
                unsafe_allow_html=True,
            )
            st.button("Account settings", icon=":material/manage_accounts:", width="stretch", key="nav_Account",
                      type="primary" if st.session_state.view == "Account" else "secondary",
                      on_click=lambda: st.session_state.update(view="Account"))
            if st.button("Sign out", icon=":material/logout:", width="stretch", key="sign_out"):
                sign_out()

# Ask signed-in users for their details once per session, or when anyone chooses "Add your details".
if st.session_state.pop("open_details_dialog", False) or (
    not IS_GUEST and profile is None and not st.session_state.onboarding_prompted
):
    st.session_state.onboarding_prompted = True
    onboarding_dialog()

# Messages from email-verification links opened while signed in.
if _flash := st.session_state.pop("flash", None):
    st.toast(_flash, icon=":material/verified:")
if _flash_error := st.session_state.pop("flash_error", None):
    st.error(_flash_error)

# Remind password users to verify their email.
if USER and not USER.get("verified") and st.session_state.view != "Account":
    _now_v = time.monotonic()
    if (_now_v - st.session_state.get("_verify_checked_at", 0.0)) > 60.0:
        _db_user = db.get_user(USER["id"])
        st.session_state._verify_checked_at = _now_v
        if _db_user and _db_user.get("email_verified_at"):
            USER["verified"] = True
    if not USER.get("verified"):
        with st.container(border=True):
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.markdown(f":material/mark_email_unread: **Please verify your email.** We sent a link to "
                        f"{html.escape(USER['email'])}. Verifying lets you recover your account if you forget your password.")
            if c2.button("Resend email", key="banner_resend", width="stretch"):
                _db_user = db.get_user(USER["id"])
                if account_ui.send_verification_email(_db_user, APP_BASE_URL):
                    st.toast("Verification email sent.", icon=":material/mail:")
                else:
                    st.toast("Please wait a while before requesting another email.", icon=":material/schedule:")


def _refresh_user():
    u = db.get_user(USER["id"])
    st.session_state.user.update(name=u.get("name"), verified=bool(u.get("email_verified_at")) or USER["provider"] == "google")


# =========================================================
# View: Account
# =========================================================
if st.session_state.view == "Account" and USER:
    account_ui.render_account_page(
        USER["id"], session_token=_cookie(SESSION_COOKIE), server_mode=SERVER_MODE,
        app_base_url=APP_BASE_URL, sign_out=sign_out, refresh_user=_refresh_user,
    )

# =========================================================
# View: Chat
# =========================================================
elif st.session_state.view == "Chat":
    if EMBED_MODE:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(
                '<div class="brand"><div class="brand-mark">₹</div>'
                '<div><div class="brand-name">FinBuddy</div>'
                '<div class="embed-sub">Personal finance assistant</div></div></div>',
                unsafe_allow_html=True,
            )
            st.button("New chat", icon=":material/edit_square:", on_click=new_chat, key="embed_new_chat")
        st.divider()
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    user_input = st.chat_input("Message FinBuddy")
    if user_input:
        prompt = user_input

    if not st.session_state.messages and not prompt:
        st.markdown(
            '<div class="welcome"><h1>How can I help with your finances?</h1>'
            "<p>Ask about budgeting, investing, taxes, or loans — or start with a suggestion below.</p></div>",
            unsafe_allow_html=True,
        )
        cols = st.container(key="suggestions").columns(2)
        for i, (title, sub, full) in enumerate(SUGGESTIONS):
            cols[i % 2].button(
                f"**{title}**  \n{sub}", key=f"sugg_{i}", width="stretch",
                on_click=queue_prompt, args=(full,),
            )

    def render(role, content, error=False):
        avatar = ":material/person:" if role == "user" else ":material/account_balance:"
        with st.chat_message(role, avatar=avatar):
            if role == "user":
                st.markdown('<span class="user-msg"></span>', unsafe_allow_html=True)
            (st.error if error else st.markdown)(md_safe(content))

    for m in st.session_state.messages:
        render(m["role"], m["content"], m.get("error", False))

    if prompt:
        created_new_chat = False
        if not IS_GUEST:
            if st.session_state.chat_id is None:
                st.session_state.chat_id = db.create_chat(USER["id"], prompt)
                st.session_state._recent_chats = None
                created_new_chat = True
            db.add_message(USER["id"], st.session_state.chat_id, "user", prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        render("user", prompt)

        error, streamed = False, False
        earlier = [{"role": m["role"], "content": m["content"]}
                   for m in st.session_state.messages[:-1] if not m.get("error")]
        with st.chat_message("assistant", avatar=":material/account_balance:"):
            if offline_mode:
                if not guardrails.is_allowed(guardrails.classify(prompt, earlier)):
                    reply = guardrails.OFF_TOPIC_REPLY
                else:
                    ctx = dict(analysis, savings=current_savings, emergency_months=emergency_months) if analysis else None
                    reply = generate_offline_response(prompt, ctx if inject_budget else None)
            elif not API_KEY_ENV:
                reply, error = ("No API key found. Add `OPENAI_API_KEY` to your `.env` file, "
                                "or enable offline demo mode in Settings."), True
            elif not OPENAI_AVAILABLE:
                reply, error = "The `openai` package is not installed in this environment.", True
            else:
                guest_limit = int(os.getenv("GUEST_RATE_LIMIT_PER_HOUR", "60") or "60")
                if IS_GUEST and guest_limit > 0 and not db.rate_limit_hit(
                    f"guest-chat:{client_ip()}", guest_limit, 3600
                ):
                    reply, error = (
                        "Guest message limit reached for this hour. Please try again later or sign in.",
                        True,
                    )
                else:
                    system = SYSTEM_PROMPT
                    if inject_budget and analysis:
                        system += (
                            "\n\nCURRENT USER BUDGET (calculated in Python — use these exact figures):\n"
                            f"- Monthly income: {format_currency(analysis['income'])}\n"
                            f"- Total expenses: {format_currency(analysis['total_expenses'])}\n"
                            f"- Remaining balance: {format_currency(analysis['remaining_balance'])}\n"
                            f"- Savings rate: {format_percentage(analysis['savings_rate_pct'])}\n"
                            f"- Status: {analysis['status']}\n"
                            f"- Expense breakdown: {analysis['expense_breakdown']}\n"
                            f"- 50/30/20 targets: {analysis['ideal_50_30_20']}\n"
                            f"- Current savings: {fmt_money(current_savings)}\n"
                            f"- Emergency cover: {fmt_months(emergency_months)} of expenses"
                        )
                    elif not analysis:
                        system += (
                            "\n\nThe user has not shared their income or expenses yet. If they ask about their own "
                            "budget, ask them to add their details on the Budget page (or share the figures in chat)."
                        )
                    history = [
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages[-10:] if not m.get("error")
                    ]
                    reply, allowed = None, False
                    with st.spinner("Thinking…"):
                        try:
                            client = OpenAI(api_key=API_KEY_ENV, base_url=active_base_url)
                            # Topic check first: off-topic questions never reach the main model.
                            allowed = guardrails.is_allowed(
                                guardrails.classify(prompt, earlier, client=client, model=selected_model))
                            if not allowed:
                                reply = guardrails.OFF_TOPIC_REPLY
                        except Exception as e:
                            reply, error = friendly_api_error(e, selected_model), True
                    if allowed and not error:
                        # Stream the answer so it appears as it is written.
                        parts = []

                        def _chunks():
                            for piece in chat_engine.stream_model(client, history, system, selected_model):
                                parts.append(piece)
                                yield md_safe(piece)

                        try:
                            st.write_stream(_chunks())
                            reply, streamed = "".join(parts), bool(parts)
                        except Exception as e:
                            if parts:  # keep what arrived and say it was cut off
                                reply, streamed = "".join(parts) + "\n\n*(The response was interrupted.)*", True
                                st.error(friendly_api_error(e, selected_model))
                            else:
                                reply, error = friendly_api_error(e, selected_model), True
            if not streamed:
                (st.error if error else st.markdown)(md_safe(reply) or "No response was returned.")
        reply = reply or "No response was returned."
        st.session_state.messages.append({"role": "assistant", "content": reply, "error": error})
        if not IS_GUEST:
            db.add_message(USER["id"], st.session_state.chat_id, "assistant", reply, is_error=error)
        if created_new_chat:
            st.rerun()  # refresh the sidebar's recent-chats list for newly created chats

    st.markdown(
        '<div class="input-note">FinBuddy provides educational information only. It is not a SEBI-registered adviser; consult a qualified professional before investing.</div>',
        unsafe_allow_html=True,
    )

# =========================================================
# View: Budget
# =========================================================
elif st.session_state.view == "Budget":
    st.title("Budget")
    st.markdown('<p class="page-sub">All figures are calculated deterministically in Python, '
                'not estimated by the language model.</p>', unsafe_allow_html=True)

    if profile is None:
        st.info("You haven't added your financial details yet. Figures will show as NA until you do.",
                icon=":material/info:")
        st.button("Add your details", icon=":material/person_add:", type="primary", key="budget_add_details",
                  on_click=lambda: st.session_state.update(open_details_dialog=True))
    else:
        with st.expander("Edit your details", icon=":material/edit:"):
            profile_form("budget_form")
            if st.button("Clear my details", icon=":material/delete:", type="tertiary"):
                if not IS_GUEST:
                    db.delete_profile(USER["id"])
                st.session_state.profile = None
                st.rerun()

    if budget_error:
        st.warning(f"Calculation error: {budget_error}")

    a = analysis or {}
    r1 = st.columns(3)
    r1[0].metric("Monthly income", fmt_money(a.get("income")))
    r1[1].metric("Total expenses", fmt_money(a.get("total_expenses")))
    r1[2].metric("Remaining balance", fmt_money(a.get("remaining_balance")))
    r2 = st.columns(3)
    r2[0].metric("Savings rate", fmt_pct(a.get("savings_rate_pct")))
    r2[1].metric("Current savings", fmt_money(current_savings))
    r2[2].metric("Emergency cover", fmt_months(emergency_months),
                 help="How many months of current expenses your savings would cover. 3–6 months is a common target.")

    if analysis:
        st.caption(f"Status: **{analysis['status']}**")

        st.write("")
        breakdown = analysis["expense_breakdown"]
        if not breakdown:
            st.caption("No expenses entered yet.")
        else:
            left, right = st.columns(2, gap="large")
            with left:
                st.subheader("Expenses by category")
                st.bar_chart(
                    pd.DataFrame({"Amount (₹)": [v["amount"] for v in breakdown.values()]}, index=list(breakdown)),
                    color="#374151", horizontal=True,
                )
            with right:
                st.subheader("Itemised")
                st.dataframe(
                    pd.DataFrame({
                        "Category": list(breakdown),
                        "Amount": [format_currency(v["amount"]) for v in breakdown.values()],
                        "% of income": [f"{v['percentage_of_income']:.1f}%" for v in breakdown.values()],
                    }),
                    width="stretch", hide_index=True,
                )

        st.divider()
        st.subheader("50/30/20 benchmark")
        st.caption("Recommended split of in-hand income: 50% needs, 30% wants, 20% savings and investments.")
        ideal = analysis["ideal_50_30_20"]
        b1, b2, b3 = st.columns(3)
        b1.metric("Needs · 50%", format_currency(ideal["needs_target_50"]))
        b2.metric("Wants · 30%", format_currency(ideal["wants_target_30"]))
        b3.metric("Savings & investments · 20%", format_currency(ideal["savings_target_20"]))

        st.write("")
        st.button("Ask FinBuddy to review this budget", icon=":material/chat:", type="primary",
                  on_click=queue_prompt, args=(SUGGESTIONS[3][2],))

# =========================================================
# View: Evaluation
# =========================================================
else:
    st.title("Evaluation")
    st.markdown('<p class="page-sub">Benchmark model responses against reference answers, '
                'expected keywords, and exact numerical results.</p>', unsafe_allow_html=True)

    with st.expander("Methodology", icon=":material/info:"):
        st.markdown(
            "- **Keyword recall** — share of expected financial terms present in the response. "
            "A lexical proxy only; it does not prove factual correctness.\n"
            "- **Numerical check** — extracts numbers from the response and verifies the expected value within tolerance.\n"
            "- **Pass criteria** — keyword recall ≥ 50% and the numerical check passes (where applicable).\n"
            "- No API calls are made unless a live evaluation is explicitly started."
        )

    try:
        test_df = load_test_cases("test_cases.csv")
    except Exception as e:
        st.error(f"Could not load test cases: {e}")
        test_df = pd.DataFrame()

    with st.expander(f"Test dataset ({len(test_df)} cases)", icon=":material/table:"):
        if not test_df.empty:
            st.dataframe(test_df[["id", "category", "question", "reference_answer", "expected_keywords",
                                  "expected_number"]], width="stretch", hide_index=True)

    st.write("")
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown("**Offline evaluation**")
        st.caption("Scores pre-recorded sample responses. No API cost.")
        if st.button("Run offline evaluation", type="primary", width="stretch", disabled=test_df.empty):
            with st.spinner("Evaluating…"):
                res, summ = run_evaluation_suite(test_df, client=None)
            st.session_state.evaluation_results, st.session_state.evaluation_summary = res, summ
    with b, st.container(border=True):
        st.markdown("**Live evaluation**")
        st.caption(f"Queries `{selected_model}` for all {len(test_df)} questions. Uses API credits.")
        confirm = st.checkbox("I confirm sending live API requests.", disabled=offline_mode)
        if st.button("Run live evaluation", width="stretch", disabled=not confirm or offline_mode or test_df.empty):
            if not API_KEY_ENV or not OPENAI_AVAILABLE:
                st.error("An API key and the `openai` package are required for live evaluation.")
            else:
                with st.spinner(f"Querying {selected_model}…"):
                    res, summ = run_evaluation_suite(
                        test_df, client=OpenAI(api_key=API_KEY_ENV, base_url=active_base_url),
                        model_name=selected_model,
                    )
                st.session_state.evaluation_results, st.session_state.evaluation_summary = res, summ

    results, summary = st.session_state.evaluation_results, st.session_state.evaluation_summary
    if results is not None and summary is not None:
        st.divider()
        st.subheader("Results")
        st.caption(summary["evaluation_mode"])
        k = st.columns(5)
        k[0].metric("Total", summary["total_tests"])
        k[1].metric("Passed", summary["passed_tests"])
        k[2].metric("Failed", summary["failed_tests"])
        k[3].metric("Pass rate", f"{summary['pass_rate_pct']}%")
        k[4].metric("Numeric accuracy", f"{summary['numerical_accuracy_pct']}%")
        st.caption(f"Average keyword recall: {summary['average_keyword_overlap_score']}% (lexical proxy)")

        flt = st.segmented_control("Filter", ["All", "Passed", "Failed"], default="All",
                                   label_visibility="collapsed")
        shown = results
        if flt == "Passed":
            shown = results[results["overall_status"] == "PASS"]
        elif flt == "Failed":
            shown = results[results["overall_status"] == "FAIL"]
        st.dataframe(
            shown[["id", "category", "question", "keyword_score", "numerical_status", "overall_status"]],
            width="stretch", hide_index=True,
            column_config={
                "id": "ID", "category": "Category", "question": "Question",
                "keyword_score": st.column_config.ProgressColumn("Keyword recall", format="%.0f%%",
                                                                 min_value=0, max_value=100),
                "numerical_status": "Numerical", "overall_status": "Result",
            },
        )

        st.subheader("Inspect a test case")
        sel = st.selectbox("Test case", results["id"].tolist(), label_visibility="collapsed")
        row = results[results["id"] == sel].iloc[0]
        badge = "badge-pass" if row["overall_status"] == "PASS" else "badge-fail"
        st.markdown(f"**{row['id']}** · {row['category']} &nbsp; "
                    f'<span class="badge {badge}">{row["overall_status"]}</span>', unsafe_allow_html=True)
        st.markdown(f"*{row['question']}*")

        i1, i2 = st.columns(2)
        with i1:
            st.markdown(f"**Keyword recall:** {row['keyword_score']}%")
            st.markdown(f"**Matched:** {', '.join(row['matched_keywords']) or '—'}")
            st.markdown(f"**Missing:** {', '.join(row['missing_keywords']) or '—'}")
        with i2:
            st.markdown(f"**Numerical check:** {row['numerical_status']}")
            if row["expected_number"] is not None:
                st.markdown(f"**Expected:** {row['expected_number']} · **Closest found:** {row['found_closest_number']}")

        r1, r2 = st.columns(2)
        with r1, st.container(border=True):
            st.markdown("**Model response**")
            st.write(row["candidate_response"])
        with r2, st.container(border=True):
            st.markdown("**Reference answer**")
            st.write(row["reference_answer"])
