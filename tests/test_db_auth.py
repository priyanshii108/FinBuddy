"""Unit tests for the persistence layer (db.py) and account security (auth.py)."""

import base64
import hashlib

import pytest
from sqlalchemy import select

import auth
import db


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    db.init_db()


@pytest.fixture
def clock(monkeypatch):
    """Controllable clock for expiry tests."""
    now = {"t": 1_800_000_000}
    monkeypatch.setattr(db, "_now", lambda: now["t"])
    return now


def legacy_pbkdf2(password: str) -> str:
    salt = b"0123456789abcdef"
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1000)
    return f"pbkdf2_sha256$1000${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


class TestPasswords:
    def test_argon2id_hash_is_salted_and_verifies(self):
        h1, h2 = auth.hash_password("Secret-123"), auth.hash_password("Secret-123")
        assert h1.startswith("$argon2id$") and h1 != h2
        assert "Secret-123" not in h1
        assert auth.verify_password("Secret-123", h1)
        assert not auth.verify_password("wrong-pass", h1)

    def test_verify_rejects_missing_or_malformed_hash(self):
        assert not auth.verify_password("x", None)
        assert not auth.verify_password("x", "garbage")

    def test_legacy_pbkdf2_hash_is_upgraded_on_sign_in(self):
        user = db.create_user("old@example.com", "Old", legacy_pbkdf2("goodpass1"))
        assert auth.authenticate("old@example.com", "goodpass1")["id"] == user["id"]
        assert db.get_user(user["id"])["password_hash"].startswith("$argon2id$")
        assert auth.authenticate("old@example.com", "goodpass1")  # still works after upgrade

    @pytest.mark.parametrize("password", ["short", "password123", "12345678", "x" * 129])
    def test_weak_or_invalid_passwords_rejected(self, password):
        with pytest.raises(auth.AuthError):
            auth.register("w@example.com", password)

    def test_password_equal_to_email_name_rejected(self):
        with pytest.raises(auth.AuthError, match="easy to guess"):
            auth.register("priyanka@example.com", "Priyanka")


class TestAccounts:
    def test_register_and_sign_in(self):
        user = auth.register("  Priya@Example.com ", "goodpass1", "Priya")
        assert user["email"] == "priya@example.com"
        assert auth.authenticate("PRIYA@example.com", "goodpass1")["id"] == user["id"]

    def test_wrong_password_and_unknown_email_share_message(self):
        auth.register("a@example.com", "goodpass1")
        with pytest.raises(auth.AuthError, match="Incorrect email or password"):
            auth.authenticate("a@example.com", "nope-nope")
        with pytest.raises(auth.AuthError, match="Incorrect email or password"):
            auth.authenticate("missing@example.com", "goodpass1")

    def test_invalid_email_rejected(self):
        with pytest.raises(auth.AuthError, match="valid email"):
            auth.register("not-an-email", "goodpass1")

    def test_duplicate_email_rejected(self):
        auth.register("c@example.com", "goodpass1")
        with pytest.raises(auth.AuthError, match="already exists"):
            auth.register("C@example.com", "goodpass2")

    def test_google_account_cannot_be_claimed_with_password(self):
        db.get_or_create_oauth_user("g@example.com", "Google User")
        with pytest.raises(auth.AuthError, match="Google"):
            auth.register("g@example.com", "goodpass1")
        with pytest.raises(auth.AuthError, match="Google"):
            auth.authenticate("g@example.com", "goodpass1")

    def test_google_sign_in_links_existing_password_account(self):
        user = auth.register("d@example.com", "goodpass1")
        assert db.get_or_create_oauth_user("D@example.com", "D")["id"] == user["id"]


class TestLockout:
    def test_locks_after_five_failures_then_unlocks(self, clock):
        auth.register("lock@example.com", "goodpass1")
        for _ in range(auth.LOCKOUT_THRESHOLD):
            with pytest.raises(auth.AuthError, match="Incorrect"):
                auth.authenticate("lock@example.com", "bad-password")
        with pytest.raises(auth.AuthError, match="Too many failed attempts"):
            auth.authenticate("lock@example.com", "goodpass1")  # even the right password is refused
        clock["t"] += auth.LOCKOUT_WINDOW_SECONDS + 1
        assert auth.authenticate("lock@example.com", "goodpass1")

    def test_success_clears_failure_count(self):
        auth.register("ok@example.com", "goodpass1")
        for _ in range(auth.LOCKOUT_THRESHOLD - 1):
            with pytest.raises(auth.AuthError):
                auth.authenticate("ok@example.com", "bad-password")
        auth.authenticate("ok@example.com", "goodpass1")
        assert db.recent_failed_logins("ok@example.com", 3600) == []


class TestSessions:
    def test_session_lifecycle(self, clock):
        uid = auth.register("s@example.com", "goodpass1")["id"]
        token = auth.start_session(uid, "pytest")
        assert db.get_session_user(token)["id"] == uid
        assert db.get_session_user("not-a-token") is None
        clock["t"] += auth.SESSION_TTL_SECONDS + 1
        assert db.get_session_user(token) is None

    def test_tokens_are_stored_hashed(self):
        uid = auth.register("h@example.com", "goodpass1")["id"]
        token = auth.start_session(uid)
        with db.engine().connect() as conn:
            stored = conn.execute(select(db.sessions.c.token_hash)).scalar_one()
        assert stored != token and stored == db.hash_token(token)

    def test_revoke_one_and_all(self):
        uid = auth.register("r@example.com", "goodpass1")["id"]
        t1, t2 = auth.start_session(uid), auth.start_session(uid)
        db.revoke_session(t1)
        assert db.get_session_user(t1) is None and db.get_session_user(t2)
        db.revoke_all_sessions(uid)
        assert db.get_session_user(t2) is None


class TestLoginTickets:
    def test_single_use_and_bound_to_device(self, clock):
        uid = auth.register("t@example.com", "goodpass1")["id"]
        ticket = auth.issue_login_ticket(uid, "device-A")
        assert db.consume_login_ticket(ticket, "device-B") is None  # wrong browser
        ticket = auth.issue_login_ticket(uid, "device-A")
        assert db.consume_login_ticket(ticket, "device-A") == uid
        assert db.consume_login_ticket(ticket, "device-A") is None  # already used

    def test_expires(self, clock):
        uid = auth.register("e@example.com", "goodpass1")["id"]
        ticket = auth.issue_login_ticket(uid, "dev")
        clock["t"] += auth.LOGIN_TICKET_TTL_SECONDS + 1
        assert db.consume_login_ticket(ticket, "dev") is None

    def test_requires_device_cookie(self):
        uid = auth.register("nd@example.com", "goodpass1")["id"]
        with pytest.raises(auth.AuthError, match="cookies"):
            auth.issue_login_ticket(uid, None)


class TestPasswordReset:
    def test_full_reset_flow(self):
        uid = auth.register("reset@example.com", "goodpass1")["id"]
        session = auth.start_session(uid)
        user, token = auth.request_password_reset("RESET@example.com")
        assert user["id"] == uid
        auth.reset_password(token, "brand-new-pass")
        assert auth.authenticate("reset@example.com", "brand-new-pass")
        with pytest.raises(auth.AuthError):
            auth.authenticate("reset@example.com", "goodpass1")
        assert db.get_session_user(session) is None  # every device signed out
        with pytest.raises(auth.AuthError, match="invalid or has expired"):
            auth.reset_password(token, "another-pass1")  # single use

    def test_unknown_and_google_emails_get_no_token(self):
        db.get_or_create_oauth_user("google@example.com", "G")
        assert auth.request_password_reset("nobody@example.com") is None
        assert auth.request_password_reset("google@example.com") is None

    def test_rate_limited(self):
        auth.register("rl@example.com", "goodpass1")
        results = [auth.request_password_reset("rl@example.com") for _ in range(auth.RESET_MAX_PER_HOUR + 1)]
        assert all(results[:-1]) and results[-1] is None

    def test_only_newest_link_works(self):
        auth.register("new@example.com", "goodpass1")
        _, old = auth.request_password_reset("new@example.com")
        _, new = auth.request_password_reset("new@example.com")
        with pytest.raises(auth.AuthError):
            auth.reset_password(old, "brand-new-pass")
        auth.reset_password(new, "brand-new-pass")

    def test_expired_link(self, clock):
        auth.register("exp@example.com", "goodpass1")
        _, token = auth.request_password_reset("exp@example.com")
        clock["t"] += auth.RESET_TTL_SECONDS + 1
        with pytest.raises(auth.AuthError, match="expired"):
            auth.reset_password(token, "brand-new-pass")

    def test_weak_new_password_rejected_and_token_kept(self):
        auth.register("weak@example.com", "goodpass1")
        _, token = auth.request_password_reset("weak@example.com")
        with pytest.raises(auth.AuthError):
            auth.reset_password(token, "short")
        auth.reset_password(token, "brand-new-pass")


class TestProfileAndChats:
    def test_profile_round_trip(self):
        uid = auth.register("p@example.com", "goodpass1")["id"]
        assert db.get_profile(uid) is None
        db.save_profile(uid, 60000, 150000, {"Rent & Housing": 18000})
        db.save_profile(uid, 65000, None, {"Rent & Housing": 20000})
        assert db.get_profile(uid) == {"income": 65000, "savings": None, "expenses": {"Rent & Housing": 20000}}
        db.delete_profile(uid)
        assert db.get_profile(uid) is None

    def test_chats_are_private_to_their_owner(self):
        alice = auth.register("alice@example.com", "goodpass1")["id"]
        bob = auth.register("bob@example.com", "goodpass1")["id"]
        chat = db.create_chat(alice, "What is a SIP?")
        db.add_message(alice, chat, "user", "What is a SIP?")
        db.add_message(alice, chat, "assistant", "A SIP is…")
        assert [m["role"] for m in db.get_messages(alice, chat)] == ["user", "assistant"]
        assert db.get_messages(bob, chat) == []
        assert db.list_chats(bob) == []
        with pytest.raises(PermissionError):
            db.add_message(bob, chat, "user", "hi")
        db.delete_chat(bob, chat)  # not Bob's chat: no effect
        assert len(db.list_chats(alice)) == 1
        db.delete_chat(alice, chat)
        assert db.list_chats(alice) == []

    def test_deleting_chat_deletes_its_messages(self):
        uid = auth.register("m@example.com", "goodpass1")["id"]
        chat = db.create_chat(uid, "x")
        db.add_message(uid, chat, "user", "hello")
        db.delete_chat(uid, chat)
        with db.engine().connect() as conn:
            assert conn.execute(select(db.messages)).first() is None

    def test_long_chat_titles_are_shortened(self):
        uid = auth.register("t2@example.com", "goodpass1")["id"]
        db.create_chat(uid, "x" * 200)
        assert len(db.list_chats(uid)[0]["title"]) <= 60


class TestEmailVerification:
    def test_verify_flow_and_single_use(self):
        user = auth.register("v@example.com", "goodpass1")
        token = auth.issue_email_verification(user)
        assert auth.verify_email(token)["email_verified_at"]
        with pytest.raises(auth.AuthError, match="invalid or has expired"):
            auth.verify_email(token)
        assert auth.issue_email_verification(db.get_user(user["id"])) is None  # already verified

    def test_only_newest_link_and_expiry(self, clock):
        user = auth.register("v2@example.com", "goodpass1")
        old, new = auth.issue_email_verification(user), auth.issue_email_verification(user)
        with pytest.raises(auth.AuthError):
            auth.verify_email(old)
        clock["t"] += auth.VERIFY_TTL_SECONDS + 1
        with pytest.raises(auth.AuthError):
            auth.verify_email(new)

    def test_resend_rate_limited(self):
        user = auth.register("v3@example.com", "goodpass1")
        tokens = [auth.issue_email_verification(user) for _ in range(auth.VERIFY_MAX_PER_HOUR + 1)]
        assert all(tokens[:-1]) and tokens[-1] is None

    def test_google_users_can_be_marked_verified(self):
        user = db.get_or_create_oauth_user("gv@example.com", "G")
        db.mark_email_verified(user["id"])
        assert db.get_user(user["id"])["email_verified_at"]


class TestAccountSettings:
    def test_change_password_keeps_current_session_only(self):
        uid = auth.register("cp@example.com", "goodpass1")["id"]
        here, elsewhere = auth.start_session(uid), auth.start_session(uid)
        with pytest.raises(auth.AuthError, match="current password is incorrect"):
            auth.change_password(uid, "wrong-pass", "brand-new-pass", here)
        with pytest.raises(auth.AuthError, match="different"):
            auth.change_password(uid, "goodpass1", "goodpass1", here)
        auth.change_password(uid, "goodpass1", "brand-new-pass", here)
        assert db.get_session_user(here) and db.get_session_user(elsewhere) is None
        assert auth.authenticate("cp@example.com", "brand-new-pass")

    def test_google_account_has_no_password_to_change(self):
        uid = db.get_or_create_oauth_user("gc@example.com", "G")["id"]
        with pytest.raises(auth.AuthError, match="Google"):
            auth.change_password(uid, "x", "brand-new-pass", None)

    def test_sessions_listing_and_revocation(self):
        uid = auth.register("sl@example.com", "goodpass1")["id"]
        keep, other = auth.start_session(uid, "Chrome"), auth.start_session(uid, "Firefox")
        assert len(db.list_sessions(uid)) == 2
        other_id = [s["id"] for s in db.list_sessions(uid) if s["token_hash"] == db.hash_token(other)][0]
        intruder = auth.register("in@example.com", "goodpass1")["id"]
        db.revoke_session_by_id(intruder, other_id)  # can't revoke someone else's session
        assert db.get_session_user(other)
        db.revoke_session_by_id(uid, other_id)
        assert db.get_session_user(other) is None and db.get_session_user(keep)

    def test_update_name(self):
        uid = auth.register("n@example.com", "goodpass1", "Old")["id"]
        db.update_name(uid, "  New Name ")
        assert db.get_user(uid)["name"] == "New Name"

    def test_export_contains_all_user_data_and_no_secrets(self):
        uid = auth.register("ex@example.com", "goodpass1", "Ex")["id"]
        db.save_profile(uid, 50000, 1000, {"Rent & Housing": 15000})
        chat = db.create_chat(uid, "SIP question")
        db.add_message(uid, chat, "user", "What is a SIP?")
        data = db.export_user_data(uid)
        assert data["account"]["email"] == "ex@example.com"
        assert data["financial_profile"]["income"] == 50000
        assert data["chats"][0]["messages"][0]["content"] == "What is a SIP?"
        assert "password_hash" not in str(data) and "$argon2" not in str(data)


class TestDeleteAccount:
    def test_requires_confirmation_and_password(self):
        uid = auth.register("del@example.com", "goodpass1")["id"]
        with pytest.raises(auth.AuthError, match="Type DELETE"):
            auth.delete_account(uid, "goodpass1", "delete")
        with pytest.raises(auth.AuthError, match="password is incorrect"):
            auth.delete_account(uid, "wrong-pass", "DELETE")
        assert db.get_user(uid)

    def test_deletes_everything_for_that_user_only(self):
        uid = auth.register("gone@example.com", "goodpass1")["id"]
        keep = auth.register("stay@example.com", "goodpass1")["id"]
        for u in (uid, keep):
            db.save_profile(u, 1000, None, {})
            db.add_message(u, db.create_chat(u, "hi"), "user", "hi")
            auth.start_session(u)
        auth.request_password_reset("gone@example.com")
        auth.issue_email_verification(db.get_user(uid))
        auth.delete_account(uid, "goodpass1", "DELETE")
        assert db.get_user(uid) is None and db.get_user_by_email("gone@example.com") is None
        with db.engine().connect() as conn:
            for table in (db.profiles, db.chats, db.sessions, db.password_resets, db.email_verifications):
                assert conn.execute(select(table).where(table.c.user_id == uid)).first() is None
            assert len(conn.execute(select(db.messages)).all()) == 1  # only the other user's message
        assert db.get_profile(keep) and db.list_chats(keep) and db.list_sessions(keep)
        auth.register("gone@example.com", "goodpass1")  # the email can be used again

    def test_google_account_needs_only_confirmation(self):
        uid = db.get_or_create_oauth_user("gdel@example.com", "G")["id"]
        auth.delete_account(uid, None, "DELETE")
        assert db.get_user(uid) is None


class TestIpRateLimits:
    def test_signup_limited_per_ip(self, monkeypatch):
        monkeypatch.setitem(auth.IP_LIMITS, "signup", (2, 3600))
        auth.register("ip1@example.com", "goodpass1", ip="203.0.113.5")
        auth.register("ip2@example.com", "goodpass1", ip="203.0.113.5")
        with pytest.raises(auth.AuthError, match="Too many requests"):
            auth.register("ip3@example.com", "goodpass1", ip="203.0.113.5")
        auth.register("ip4@example.com", "goodpass1", ip="198.51.100.7")  # other networks unaffected

    def test_reset_limited_per_ip_regardless_of_email(self, monkeypatch):
        monkeypatch.setitem(auth.IP_LIMITS, "reset", (1, 3600))
        auth.request_password_reset("unknown1@example.com", ip="203.0.113.9")
        with pytest.raises(auth.AuthError, match="Too many requests"):
            auth.request_password_reset("unknown2@example.com", ip="203.0.113.9")


def test_migration_adds_new_columns_to_existing_database(tmp_path, monkeypatch):
    """A database created by an older FinBuddy version (no email_verified_at) is upgraded in place."""
    import sqlite3
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL UNIQUE, "
                 "name TEXT, password_hash TEXT, created_at TEXT NOT NULL)")
    conn.execute("INSERT INTO users (email, name, password_hash, created_at) VALUES ('old@example.com', 'Old', NULL, '2026-01-01')")
    conn.commit()
    conn.close()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    db.init_db()
    db.init_db()  # idempotent
    user = db.get_user_by_email("old@example.com")
    assert user["name"] == "Old" and user["email_verified_at"] is None
