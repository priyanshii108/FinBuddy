"""
app.py - FinBuddy server entry point.

Run with:   streamlit run app.py

Wraps the Streamlit UI (streamlit_app.py) in an ASGI app that adds the secure
sign-in routes (/auth/complete, /auth/logout), security headers and a startup
hook that prepares the database. See auth_routes.py for details.
"""

import os

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
os.environ["FINBUDDY_SERVER"] = "1"  # tells the UI that persistent sign-in is available
# On Render, default the public URL (used in email links) to the service's own https:// address.
if not os.getenv("APP_BASE_URL", "").strip() and os.getenv("RENDER_EXTERNAL_URL"):
    os.environ["APP_BASE_URL"] = os.environ["RENDER_EXTERNAL_URL"]

import logging  # noqa: E402

# Application logs (sign-ins, password resets, email delivery, startup checks) go to stderr,
# where hosting platforms collect them. Passwords, tokens and email contents are never logged
# (except development emails when SMTP is not configured).
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
_finbuddy_logger = logging.getLogger("finbuddy")
_finbuddy_logger.setLevel(logging.INFO)
_finbuddy_logger.addHandler(_handler)
_finbuddy_logger.propagate = False

import streamlit as st  # noqa: E402

from auth_routes import lifespan, middleware, routes  # noqa: E402

app = st.App(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "streamlit_app.py"),
    routes=routes,
    middleware=middleware,
    lifespan=lifespan,
)
