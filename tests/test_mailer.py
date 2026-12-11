"""Tests for mailer configuration and the Brevo HTTPS sender (no network) and database URL handling."""

import io
import json
import urllib.error

import pytest

import db
import mailer

EMAIL_VARS = ["BREVO_API_KEY", "SMTP_HOST", "SMTP_PORT", "SMTP_USERNAME", "SMTP_PASSWORD", "SMTP_FROM", "APP_ENV"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in EMAIL_VARS:
        monkeypatch.delenv(var, raising=False)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_nothing_configured():
    assert not mailer.email_configured()


def test_brevo_needs_key_and_sender(monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-test")
    assert not mailer.brevo_configured()
    monkeypatch.setenv("SMTP_FROM", "FinBuddy <sender@example.com>")
    assert mailer.brevo_configured() and mailer.email_configured()


def test_smtp_username_without_password_is_not_configured(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.gmail.com")
    monkeypatch.setenv("SMTP_FROM", "sender@example.com")
    monkeypatch.setenv("SMTP_USERNAME", "sender@example.com")
    assert not mailer.email_configured()
    monkeypatch.setenv("SMTP_PASSWORD", "app-password")
    assert mailer.email_configured() and not mailer.brevo_configured()


def test_brevo_request(monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", " xkeysib-test ")
    monkeypatch.setenv("SMTP_FROM", "FinBuddy <sender@example.com>")
    sent = {}

    def fake_urlopen(req, timeout):
        sent.update(url=req.full_url, method=req.get_method(), key=req.get_header("Api-key"),
                    body=json.loads(req.data))
        return FakeResponse(b'{"messageId": "1"}')

    monkeypatch.setattr(mailer.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(mailer.smtplib, "SMTP", lambda *a, **k: pytest.fail("SMTP must not be used"))
    mailer._deliver("user@example.com", "Subject", "Plain text", "<p>HTML</p>")

    assert sent["url"] == mailer.BREVO_URL and sent["method"] == "POST" and sent["key"] == "xkeysib-test"
    assert sent["body"] == {
        "sender": {"email": "sender@example.com", "name": "FinBuddy"},
        "to": [{"email": "user@example.com"}],
        "subject": "Subject", "textContent": "Plain text", "htmlContent": "<p>HTML</p>",
        "headers": {"X-Mailin-Track-Clicks": "0", "X-Mailin-Track-Opens": "0"},
    }


def test_brevo_error_includes_reason(monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-test")
    monkeypatch.setenv("SMTP_FROM", "sender@example.com")

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {},
                                     io.BytesIO(b'{"message": "sender not valid"}'))

    monkeypatch.setattr(mailer.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="400.*sender not valid"):
        mailer._deliver("user@example.com", "Subject", "Text")


def test_unconfigured_development_email_is_logged(caplog):
    with caplog.at_level("WARNING", logger="finbuddy.mailer"):
        mailer.send_email("user@example.com", "Reset", "link: http://localhost/?reset=abc")
    assert "DEVELOPMENT EMAIL" in caplog.text and "reset=abc" in caplog.text


@pytest.mark.parametrize("given, expected", [
    ("postgres://u:p@host/db?sslmode=require", "postgresql+psycopg://u:p@host/db?sslmode=require"),
    ("postgresql://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
    ("postgresql+psycopg://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
    ("sqlite:///tmp/x.db", "sqlite:///tmp/x.db"),
])
def test_database_url_selects_psycopg3(monkeypatch, given, expected):
    monkeypatch.setenv("DATABASE_URL", given)
    assert db.database_url() == expected
