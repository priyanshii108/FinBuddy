"""
auth_routes.py - HTTP routes and middleware that give FinBuddy persistent, secure sign-in.

Why HTTP routes? Streamlit talks to the browser over a WebSocket, which cannot set
HttpOnly cookies. So the flow is:

1. The Streamlit UI verifies the email + password and issues a one-time ticket
   (60 seconds, single use, bound to this browser's device cookie).
2. The browser is sent to GET /auth/complete?ticket=..., which exchanges the ticket for
   a session and sets the `finbuddy_session` cookie: HttpOnly (invisible to JavaScript),
   SameSite=Lax, Secure on HTTPS, 30-day lifetime.
3. On every page load the UI reads that cookie server-side (st.context.cookies) and
   looks the session up in the database, so the user stays signed in.
4. POST /auth/logout revokes the session in the database and deletes the cookie.
"""

import logging
import os
import secrets
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Route

import auth
import db
import mailer

log = logging.getLogger("finbuddy.server")

SESSION_COOKIE = "finbuddy_session"
DEVICE_COOKIE = "finbuddy_device"
DEVICE_COOKIE_MAX_AGE = 400 * 24 * 3600  # browsers cap cookie lifetime at 400 days


def _is_https(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    # Behind a TLS-terminating proxy (set TRUST_PROXY_HEADERS=1 only when you run behind one).
    return os.getenv("TRUST_PROXY_HEADERS") == "1" and request.headers.get("x-forwarded-proto") == "https"


def _no_store(response: Response) -> Response:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return response


def _same_origin(request: Request) -> bool:
    """Reject cross-site POSTs (defence in depth on top of SameSite cookies)."""
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return True
    return urlparse(origin).netloc == request.headers.get("host", "")


async def complete_sign_in(request: Request) -> Response:
    ticket = request.query_params.get("ticket", "")
    device_id = request.cookies.get(DEVICE_COOKIE, "")
    user_id = await run_in_threadpool(db.consume_login_ticket, ticket, device_id)
    if not user_id:
        return _no_store(RedirectResponse("/?auth_error=link_expired", status_code=303))

    token = await run_in_threadpool(auth.start_session, user_id, request.headers.get("user-agent", ""))
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(
        SESSION_COOKIE, token, max_age=auth.SESSION_TTL_SECONDS, path="/",
        httponly=True, samesite="lax", secure=_is_https(request),
    )
    return _no_store(response)


async def sign_out(request: Request) -> Response:
    if not _same_origin(request):
        return Response(status_code=403)
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        await run_in_threadpool(db.revoke_session, token)
    response = Response(status_code=204)
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax", secure=_is_https(request))
    return _no_store(response)


class SecurityMiddleware(BaseHTTPMiddleware):
    """Adds security headers and gives each browser a random, HttpOnly device id."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        h = response.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        frame_ancestors = (
            os.getenv("ALLOWED_FRAME_ANCESTORS", "").replace("\r", "").replace("\n", "").strip()
        )
        if frame_ancestors:
            # Allow configured financial websites to embed FinBuddy via <iframe>.
            h.setdefault("Content-Security-Policy", f"frame-ancestors {frame_ancestors}")
        else:
            h.setdefault("X-Frame-Options", "SAMEORIGIN")
        h.setdefault("Referrer-Policy", "no-referrer")  # never leak reset/sign-in tokens in Referer
        h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if _is_https(request):
            h.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if DEVICE_COOKIE not in request.cookies and not request.url.path.startswith("/_stcore/"):
            response.set_cookie(
                DEVICE_COOKIE, secrets.token_urlsafe(32), max_age=DEVICE_COOKIE_MAX_AGE, path="/",
                httponly=True, samesite="lax", secure=_is_https(request),
            )
        return response


async def health(request: Request) -> Response:
    """Liveness/readiness probe for load balancers and hosting platforms."""
    try:
        await run_in_threadpool(db.ping)
    except Exception:
        log.exception("health check: database unavailable")
        return JSONResponse({"status": "error", "database": "unavailable"}, status_code=503)
    return JSONResponse({"status": "ok"})


def check_production_config() -> None:
    """Log loud warnings for settings that real users depend on."""
    if not mailer.email_configured():
        log.warning("Email is not configured (BREVO_API_KEY or SMTP_*): verification and password-reset emails will NOT be delivered.")
    if mailer.is_production():
        base = os.getenv("APP_BASE_URL", "")
        if not base.startswith("https://"):
            log.error("APP_BASE_URL must be your public https:// address in production (currently %r).", base)
        if not os.getenv("SUPPORT_EMAIL"):
            log.error("SUPPORT_EMAIL is not set: the Privacy Policy and Terms show a placeholder contact address.")
        if db.database_url().startswith("sqlite"):
            log.warning("Using SQLite in production. Use a managed PostgreSQL database (DATABASE_URL) for real users.")


@asynccontextmanager
async def lifespan(app):
    await run_in_threadpool(db.init_db)
    await run_in_threadpool(db.purge_expired)
    check_production_config()
    log.info("FinBuddy server started (database: %s)", db.engine().dialect.name)
    yield


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/auth/complete", complete_sign_in, methods=["GET"]),
    Route("/auth/logout", sign_out, methods=["POST"]),
]
middleware = [Middleware(SecurityMiddleware)]
