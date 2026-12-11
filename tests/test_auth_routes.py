"""Tests for the secure sign-in HTTP routes and middleware (auth_routes.py)."""

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

import auth
import auth_routes
import db


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'routes.db'}")
    db.init_db()
    app = Starlette(
        routes=auth_routes.routes + [Route("/", lambda request: PlainTextResponse("home"))],
        middleware=auth_routes.middleware,
    )
    return TestClient(app, base_url="http://testserver", follow_redirects=False)


def _device(client) -> str:
    client.get("/")
    return client.cookies.get(auth_routes.DEVICE_COOKIE)


def test_device_cookie_and_security_headers(client):
    resp = client.get("/")
    cookie_header = resp.headers["set-cookie"]
    assert auth_routes.DEVICE_COOKIE in cookie_header
    assert "httponly" in cookie_header.lower() and "samesite=lax" in cookie_header.lower()
    assert resp.headers["x-frame-options"] == "SAMEORIGIN"
    assert "content-security-policy" not in {k.lower() for k in resp.headers}
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["referrer-policy"] == "no-referrer"


def test_allowed_frame_ancestors_header(client, monkeypatch):
    monkeypatch.setenv("ALLOWED_FRAME_ANCESTORS", "https://finance.example.com https://partner.example.com")
    resp = client.get("/")
    assert "x-frame-options" not in {k.lower() for k in resp.headers}
    assert resp.headers["content-security-policy"] == (
        "frame-ancestors https://finance.example.com https://partner.example.com"
    )


def test_ticket_exchange_sets_httponly_session_cookie(client):
    uid = auth.register("u@example.com", "goodpass1")["id"]
    ticket = auth.issue_login_ticket(uid, _device(client))
    resp = client.get(f"/auth/complete?ticket={ticket}")
    assert resp.status_code == 303 and resp.headers["location"] == "/"
    set_cookie = resp.headers["set-cookie"].lower()
    assert auth_routes.SESSION_COOKIE in set_cookie and "httponly" in set_cookie and "samesite=lax" in set_cookie
    assert resp.headers["cache-control"] == "no-store"
    token = client.cookies.get(auth_routes.SESSION_COOKIE)
    assert db.get_session_user(token)["id"] == uid


def test_ticket_reuse_and_other_browser_rejected(client):
    uid = auth.register("v@example.com", "goodpass1")["id"]
    ticket = auth.issue_login_ticket(uid, "someone-elses-device")
    _device(client)
    resp = client.get(f"/auth/complete?ticket={ticket}")
    assert resp.headers["location"] == "/?auth_error=link_expired"
    assert auth_routes.SESSION_COOKIE not in client.cookies

    ticket = auth.issue_login_ticket(uid, client.cookies.get(auth_routes.DEVICE_COOKIE))
    client.get(f"/auth/complete?ticket={ticket}")
    client.cookies.delete(auth_routes.SESSION_COOKIE)
    assert client.get(f"/auth/complete?ticket={ticket}").headers["location"] == "/?auth_error=link_expired"


def test_logout_revokes_session_and_clears_cookie(client):
    uid = auth.register("w@example.com", "goodpass1")["id"]
    client.get(f"/auth/complete?ticket={auth.issue_login_ticket(uid, _device(client))}")
    token = client.cookies.get(auth_routes.SESSION_COOKIE)
    resp = client.post("/auth/logout", headers={"origin": "http://testserver"})
    assert resp.status_code == 204
    assert db.get_session_user(token) is None
    assert auth_routes.SESSION_COOKIE not in client.cookies


def test_cross_site_logout_rejected(client):
    uid = auth.register("x@example.com", "goodpass1")["id"]
    client.get(f"/auth/complete?ticket={auth.issue_login_ticket(uid, _device(client))}")
    token = client.cookies.get(auth_routes.SESSION_COOKIE)
    assert client.post("/auth/logout", headers={"origin": "https://evil.example"}).status_code == 403
    assert db.get_session_user(token)


def test_logout_requires_post(client):
    assert client.get("/auth/logout").status_code == 405


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200 and resp.json() == {"status": "ok"}
