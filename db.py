"""
db.py - Persistence layer for FinBuddy (SQLAlchemy Core).

Works with any SQLAlchemy-supported database through DATABASE_URL:
  - Local / classroom (default):  sqlite:///data/finbuddy.db
  - Production (recommended):     postgresql+psycopg://user:password@host:5432/finbuddy

Stores user accounts, login sessions, password-reset tokens, financial profiles and
chat history. Secrets (session tokens, login tickets, reset tokens) are stored only
as SHA-256 hashes, so a leaked database cannot be used to hijack accounts.
"""

import hashlib
import json
import os
import stat
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Dict, List, Optional

from sqlalchemy import (
    Column, ForeignKey, Index, Integer, MetaData, Float, String, Table, Text,
    create_engine, delete, event, func, insert, inspect, select, text, update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SQLITE_PATH = os.path.join(PROJECT_DIR, "data", "finbuddy.db")

metadata = MetaData()

users = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("email", String(320), nullable=False, unique=True),
    Column("name", String(200)),
    Column("password_hash", String(255)),  # NULL for Google-only accounts
    Column("created_at", String(40), nullable=False),
    Column("email_verified_at", Integer),  # NULL until the user clicks the verification link
)

profiles = Table(
    "profiles", metadata,
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
    Column("income", Float, nullable=False),
    Column("savings", Float),
    Column("expenses_json", Text, nullable=False, default="{}"),
    Column("updated_at", String(40), nullable=False),
)

chats = Table(
    "chats", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("title", String(200), nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("updated_at", String(40), nullable=False),
    Index("idx_chats_user", "user_id", "updated_at"),
)

messages = Table(
    "messages", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("chat_id", Integer, ForeignKey("chats.id", ondelete="CASCADE"), nullable=False),
    Column("role", String(16), nullable=False),
    Column("content", Text, nullable=False),
    Column("is_error", Integer, nullable=False, default=0),
    Column("created_at", String(40), nullable=False),
    Index("idx_messages_chat", "chat_id", "id"),
)

sessions = Table(
    "sessions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("token_hash", String(64), nullable=False, unique=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("created_at", Integer, nullable=False),
    Column("expires_at", Integer, nullable=False),
    Column("last_seen_at", Integer, nullable=False),
    Column("user_agent", String(300)),
    Index("idx_sessions_user", "user_id"),
)

# One-time tickets that hand a verified sign-in from the Streamlit UI to the HTTP
# route that sets the HttpOnly session cookie. Bound to the browser's device cookie.
login_tickets = Table(
    "login_tickets", metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("device_hash", String(64), nullable=False),
    Column("expires_at", Integer, nullable=False),
)

password_resets = Table(
    "password_resets", metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("created_at", Integer, nullable=False),
    Column("expires_at", Integer, nullable=False),
    Column("used_at", Integer),
    Index("idx_resets_user", "user_id", "created_at"),
)

email_verifications = Table(
    "email_verifications", metadata,
    Column("token_hash", String(64), primary_key=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("created_at", Integer, nullable=False),
    Column("expires_at", Integer, nullable=False),
    Index("idx_verifications_user", "user_id", "created_at"),
)

# Generic sliding-window rate limiter (sign-ups per IP, reset requests per IP, ...).
rate_events = Table(
    "rate_events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("bucket", String(200), nullable=False),
    Column("created_at", Integer, nullable=False),
    Index("idx_rate_bucket", "bucket", "created_at"),
)

login_attempts = Table(
    "login_attempts", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("email", String(320), nullable=False),
    Column("attempted_at", Integer, nullable=False),
    Index("idx_attempts_email", "email", "attempted_at"),
)


# ---------------------------------------------------------
# Engine
# ---------------------------------------------------------
def database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        # Hosts (Neon, Render, Supabase, Heroku) hand out postgres:// or postgresql:// URLs, which
        # SQLAlchemy maps to psycopg2. FinBuddy ships psycopg 3, so select that driver explicitly.
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix):]
        return url
    path = os.getenv("FINBUDDY_DB_PATH", DEFAULT_SQLITE_PATH)
    return f"sqlite:///{path}"


@lru_cache(maxsize=8)
def _engine_for(url: str) -> Engine:
    if url.startswith("sqlite"):
        path = url.split("sqlite:///", 1)[-1]
        if path and path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        engine = create_engine(url, connect_args={"timeout": 15, "check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON")
            cur.execute("PRAGMA journal_mode = WAL")
            cur.close()
    else:
        engine = create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10)
    return engine


def engine() -> Engine:
    return _engine_for(database_url())


# Columns added after the first release. create_all() creates missing tables but never
# alters existing ones, so new columns are added here (idempotent, works on SQLite and PostgreSQL).
_ADDED_COLUMNS = [
    ("users", "email_verified_at", "INTEGER"),
]


def _migrate(eng: Engine) -> None:
    insp = inspect(eng)
    with eng.begin() as conn:
        for table, column, ddl_type in _ADDED_COLUMNS:
            if column not in {c["name"] for c in insp.get_columns(table)}:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}"))


def init_db() -> None:
    eng = engine()
    metadata.create_all(eng)
    _migrate(eng)
    if eng.dialect.name == "sqlite":  # restrict the local database file to its owner
        path = eng.url.database
        if path and os.path.exists(path):
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def ping() -> None:
    with engine().connect() as conn:
        conn.execute(text("SELECT 1"))


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _now() -> int:
    return int(time.time())


def hash_token(token: str) -> str:
    return hashlib.sha256((token or "").encode("utf-8")).hexdigest()


# ---------------------------------------------------------
# Users
# ---------------------------------------------------------
def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def _row(r) -> Optional[Dict]:
    return dict(r._mapping) if r is not None else None


def get_user_by_email(email: str) -> Optional[Dict]:
    with engine().connect() as conn:
        return _row(conn.execute(select(users).where(users.c.email == normalize_email(email))).first())


def get_user(user_id: int) -> Optional[Dict]:
    with engine().connect() as conn:
        return _row(conn.execute(select(users).where(users.c.id == user_id)).first())


def create_user(email: str, name: Optional[str], password_hash: Optional[str]) -> Dict:
    """Insert a user. Raises sqlalchemy.exc.IntegrityError if the email already exists."""
    with engine().begin() as conn:
        res = conn.execute(insert(users).values(
            email=normalize_email(email), name=(name or "").strip() or None,
            password_hash=password_hash, created_at=_iso_now(),
        ))
        user_id = res.inserted_primary_key[0]
    return get_user(user_id)


def set_password_hash(user_id: int, password_hash: str) -> None:
    with engine().begin() as conn:
        conn.execute(update(users).where(users.c.id == user_id).values(password_hash=password_hash))


def get_or_create_oauth_user(email: str, name: Optional[str]) -> Dict:
    """Find the account for an identity-provider-verified email, creating it if needed."""
    user = get_user_by_email(email)
    if user:
        if name and not user.get("name"):
            with engine().begin() as conn:
                conn.execute(update(users).where(users.c.id == user["id"]).values(name=name))
            user["name"] = name
        return user
    try:
        return create_user(email, name, password_hash=None)
    except IntegrityError:  # created concurrently
        return get_user_by_email(email)


# ---------------------------------------------------------
# Sessions ("stay signed in")
# ---------------------------------------------------------
def create_session(user_id: int, token: str, ttl_seconds: int, user_agent: str = "") -> None:
    now = _now()
    with engine().begin() as conn:
        conn.execute(insert(sessions).values(
            token_hash=hash_token(token), user_id=user_id, created_at=now,
            expires_at=now + ttl_seconds, last_seen_at=now, user_agent=(user_agent or "")[:300],
        ))


def get_session_user(token: str) -> Optional[Dict]:
    """Return the user for a valid, unexpired session token, else None."""
    if not token:
        return None
    now = _now()
    with engine().begin() as conn:
        row = conn.execute(
            select(users, sessions.c.id.label("session_id"), sessions.c.last_seen_at)
            .join(sessions, sessions.c.user_id == users.c.id)
            .where(sessions.c.token_hash == hash_token(token), sessions.c.expires_at > now)
        ).first()
        if row is None:
            return None
        if now - row.last_seen_at > 300:  # record activity at most every 5 minutes
            conn.execute(update(sessions).where(sessions.c.id == row.session_id).values(last_seen_at=now))
    user = dict(row._mapping)
    user.pop("session_id", None)
    user.pop("last_seen_at", None)
    return user


def revoke_session(token: str) -> None:
    with engine().begin() as conn:
        conn.execute(delete(sessions).where(sessions.c.token_hash == hash_token(token)))


def revoke_all_sessions(user_id: int) -> None:
    with engine().begin() as conn:
        conn.execute(delete(sessions).where(sessions.c.user_id == user_id))


def purge_expired() -> None:
    """Housekeeping: remove expired sessions, tickets, reset tokens and old login attempts."""
    now = _now()
    with engine().begin() as conn:
        conn.execute(delete(sessions).where(sessions.c.expires_at <= now))
        conn.execute(delete(login_tickets).where(login_tickets.c.expires_at <= now))
        conn.execute(delete(password_resets).where(password_resets.c.expires_at <= now - 86400))
        conn.execute(delete(login_attempts).where(login_attempts.c.attempted_at <= now - 86400))
        conn.execute(delete(email_verifications).where(email_verifications.c.expires_at <= now))
        conn.execute(delete(rate_events).where(rate_events.c.created_at <= now - 86400))


# ---------------------------------------------------------
# One-time login tickets
# ---------------------------------------------------------
def create_login_ticket(user_id: int, token: str, device_id: str, ttl_seconds: int = 60) -> None:
    with engine().begin() as conn:
        conn.execute(insert(login_tickets).values(
            token_hash=hash_token(token), user_id=user_id,
            device_hash=hash_token(device_id), expires_at=_now() + ttl_seconds,
        ))


def consume_login_ticket(token: str, device_id: str) -> Optional[int]:
    """Validate and delete a ticket (single use). Returns the user id if valid for this device."""
    if not token or not device_id:
        return None
    with engine().begin() as conn:
        row = conn.execute(select(login_tickets).where(login_tickets.c.token_hash == hash_token(token))).first()
        if row is None:
            return None
        conn.execute(delete(login_tickets).where(login_tickets.c.token_hash == row.token_hash))
        if row.expires_at <= _now() or row.device_hash != hash_token(device_id):
            return None
        return row.user_id


# ---------------------------------------------------------
# Password reset tokens
# ---------------------------------------------------------
def create_password_reset(user_id: int, token: str, ttl_seconds: int) -> None:
    now = _now()
    with engine().begin() as conn:
        # Only the newest link is valid.
        conn.execute(update(password_resets)
                     .where(password_resets.c.user_id == user_id, password_resets.c.used_at.is_(None))
                     .values(used_at=now))
        conn.execute(insert(password_resets).values(
            token_hash=hash_token(token), user_id=user_id, created_at=now, expires_at=now + ttl_seconds,
        ))


def count_recent_resets(user_id: int, window_seconds: int) -> int:
    with engine().connect() as conn:
        return conn.execute(
            select(func.count()).select_from(password_resets)
            .where(password_resets.c.user_id == user_id, password_resets.c.created_at > _now() - window_seconds)
        ).scalar_one()


def get_valid_reset(token: str) -> Optional[int]:
    """User id for an unused, unexpired reset token (does not consume it)."""
    token = (token or "").strip()
    if not token:
        return None
    with engine().connect() as conn:
        row = conn.execute(select(password_resets).where(
            password_resets.c.token_hash == hash_token(token),
            password_resets.c.used_at.is_(None),
            password_resets.c.expires_at > _now(),
        )).first()
    return row.user_id if row else None


def complete_password_reset(token: str, new_password_hash: str) -> Optional[int]:
    """Atomically consume the token, set the new password and sign out every session."""
    token = (token or "").strip()
    if not token:
        return None
    now = _now()
    with engine().begin() as conn:
        res = conn.execute(
            update(password_resets)
            .where(password_resets.c.token_hash == hash_token(token),
                   password_resets.c.used_at.is_(None), password_resets.c.expires_at > now)
            .values(used_at=now)
        )
        if res.rowcount != 1:
            return None
        user_id = conn.execute(select(password_resets.c.user_id)
                               .where(password_resets.c.token_hash == hash_token(token))).scalar_one()
        conn.execute(update(users).where(users.c.id == user_id).values(password_hash=new_password_hash))
        conn.execute(delete(sessions).where(sessions.c.user_id == user_id))
        conn.execute(delete(login_attempts).where(
            login_attempts.c.email == select(users.c.email).where(users.c.id == user_id).scalar_subquery()))
        return user_id


# ---------------------------------------------------------
# Failed-login throttling
# ---------------------------------------------------------
def record_failed_login(email: str) -> None:
    with engine().begin() as conn:
        conn.execute(insert(login_attempts).values(email=normalize_email(email), attempted_at=_now()))


def recent_failed_logins(email: str, window_seconds: int) -> List[int]:
    with engine().connect() as conn:
        return list(conn.execute(
            select(login_attempts.c.attempted_at)
            .where(login_attempts.c.email == normalize_email(email),
                   login_attempts.c.attempted_at > _now() - window_seconds)
            .order_by(login_attempts.c.attempted_at)
        ).scalars())


def clear_failed_logins(email: str) -> None:
    with engine().begin() as conn:
        conn.execute(delete(login_attempts).where(login_attempts.c.email == normalize_email(email)))


# ---------------------------------------------------------
# Email verification
# ---------------------------------------------------------
def create_email_verification(user_id: int, token: str, ttl_seconds: int) -> None:
    now = _now()
    with engine().begin() as conn:
        conn.execute(delete(email_verifications).where(email_verifications.c.user_id == user_id))  # newest only
        conn.execute(insert(email_verifications).values(
            token_hash=hash_token(token), user_id=user_id, created_at=now, expires_at=now + ttl_seconds))


def complete_email_verification(token: str) -> Optional[int]:
    """Consume a verification token and mark the email verified. Returns the user id or None."""
    token = (token or "").strip()
    if not token:
        return None
    now = _now()
    with engine().begin() as conn:
        row = conn.execute(select(email_verifications).where(
            email_verifications.c.token_hash == hash_token(token), email_verifications.c.expires_at > now)).first()
        if row is None:
            return None
        conn.execute(delete(email_verifications).where(email_verifications.c.user_id == row.user_id))
        conn.execute(update(users).where(users.c.id == row.user_id, users.c.email_verified_at.is_(None))
                     .values(email_verified_at=now))
        return row.user_id


def mark_email_verified(user_id: int) -> None:
    with engine().begin() as conn:
        conn.execute(update(users).where(users.c.id == user_id, users.c.email_verified_at.is_(None))
                     .values(email_verified_at=_now()))


# ---------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------
def rate_limit_hit(bucket: str, limit: int, window_seconds: int) -> bool:
    """Record an event in `bucket`; return False (and record nothing) if the limit is already reached."""
    now = _now()
    with engine().begin() as conn:
        count = conn.execute(select(func.count()).select_from(rate_events).where(
            rate_events.c.bucket == bucket, rate_events.c.created_at > now - window_seconds)).scalar_one()
        if count >= limit:
            return False
        conn.execute(insert(rate_events).values(bucket=bucket[:200], created_at=now))
        return True


# ---------------------------------------------------------
# Account management
# ---------------------------------------------------------
def update_name(user_id: int, name: str) -> None:
    with engine().begin() as conn:
        conn.execute(update(users).where(users.c.id == user_id).values(name=(name or "").strip()[:200] or None))


def list_sessions(user_id: int) -> List[Dict]:
    with engine().connect() as conn:
        rows = conn.execute(
            select(sessions.c.id, sessions.c.token_hash, sessions.c.created_at, sessions.c.last_seen_at,
                   sessions.c.user_agent)
            .where(sessions.c.user_id == user_id, sessions.c.expires_at > _now())
            .order_by(sessions.c.last_seen_at.desc())
        ).all()
    return [dict(r._mapping) for r in rows]


def revoke_session_by_id(user_id: int, session_id: int) -> None:
    with engine().begin() as conn:
        conn.execute(delete(sessions).where(sessions.c.id == session_id, sessions.c.user_id == user_id))


def revoke_other_sessions(user_id: int, keep_token: Optional[str]) -> None:
    with engine().begin() as conn:
        stmt = delete(sessions).where(sessions.c.user_id == user_id)
        if keep_token:
            stmt = stmt.where(sessions.c.token_hash != hash_token(keep_token))
        conn.execute(stmt)


def export_user_data(user_id: int) -> Dict:
    """Everything FinBuddy stores about a user, for the 'Download my data' feature."""
    user = get_user(user_id)
    data = {
        "exported_at": _iso_now(),
        "account": {
            "email": user["email"], "name": user.get("name"), "created_at": user["created_at"],
            "has_password": bool(user.get("password_hash")),
            "email_verified": bool(user.get("email_verified_at")),
        },
        "financial_profile": get_profile(user_id),
        "chats": [],
    }
    for chat in list_chats(user_id, limit=10_000):
        data["chats"].append({
            "title": chat["title"], "updated_at": chat["updated_at"],
            "messages": [{"role": m["role"], "content": m["content"]} for m in get_messages(user_id, chat["id"])],
        })
    return data


def delete_user(user_id: int) -> None:
    """Permanently delete a user and all of their data (cascades to every related table)."""
    with engine().begin() as conn:
        email = conn.execute(select(users.c.email).where(users.c.id == user_id)).scalar()
        chat_ids = select(chats.c.id).where(chats.c.user_id == user_id).scalar_subquery()
        conn.execute(delete(messages).where(messages.c.chat_id.in_(chat_ids)))
        for table in (chats, profiles, sessions, login_tickets, password_resets, email_verifications):
            conn.execute(delete(table).where(table.c.user_id == user_id))
        if email:
            conn.execute(delete(login_attempts).where(login_attempts.c.email == email))
        conn.execute(delete(users).where(users.c.id == user_id))


# ---------------------------------------------------------
# Financial profile
# ---------------------------------------------------------
def get_profile(user_id: int) -> Optional[Dict]:
    with engine().connect() as conn:
        row = conn.execute(select(profiles).where(profiles.c.user_id == user_id)).first()
    if row is None:
        return None
    return {"income": row.income, "savings": row.savings, "expenses": json.loads(row.expenses_json or "{}")}


def save_profile(user_id: int, income: float, savings: Optional[float], expenses: Dict[str, float]) -> None:
    values = dict(income=income, savings=savings, expenses_json=json.dumps(expenses), updated_at=_iso_now())
    with engine().begin() as conn:
        res = conn.execute(update(profiles).where(profiles.c.user_id == user_id).values(**values))
        if res.rowcount == 0:
            conn.execute(insert(profiles).values(user_id=user_id, **values))


def delete_profile(user_id: int) -> None:
    with engine().begin() as conn:
        conn.execute(delete(profiles).where(profiles.c.user_id == user_id))


# ---------------------------------------------------------
# Chats and messages
# ---------------------------------------------------------
def create_chat(user_id: int, title: str) -> int:
    now = _iso_now()
    title = " ".join((title or "New chat").split())
    if len(title) > 60:
        title = title[:57].rstrip() + "…"
    with engine().begin() as conn:
        res = conn.execute(insert(chats).values(user_id=user_id, title=title, created_at=now, updated_at=now))
        return res.inserted_primary_key[0]


def list_chats(user_id: int, limit: int = 30) -> List[Dict]:
    with engine().connect() as conn:
        rows = conn.execute(
            select(chats.c.id, chats.c.title, chats.c.updated_at)
            .where(chats.c.user_id == user_id)
            .order_by(chats.c.updated_at.desc(), chats.c.id.desc()).limit(limit)
        ).all()
    return [dict(r._mapping) for r in rows]


def add_message(user_id: int, chat_id: int, role: str, content: str, is_error: bool = False) -> None:
    """Append a message to a chat owned by user_id."""
    if role not in ("user", "assistant"):
        raise ValueError("role must be 'user' or 'assistant'")
    now = _iso_now()
    with engine().begin() as conn:
        owner = conn.execute(select(chats.c.user_id).where(chats.c.id == chat_id)).scalar()
        if owner != user_id:
            raise PermissionError("Chat does not belong to this user.")
        conn.execute(insert(messages).values(
            chat_id=chat_id, role=role, content=content, is_error=int(is_error), created_at=now))
        conn.execute(update(chats).where(chats.c.id == chat_id).values(updated_at=now))


def get_messages(user_id: int, chat_id: int) -> List[Dict]:
    """Messages of a chat, only if it belongs to user_id."""
    with engine().connect() as conn:
        rows = conn.execute(
            select(messages.c.role, messages.c.content, messages.c.is_error)
            .join(chats, chats.c.id == messages.c.chat_id)
            .where(messages.c.chat_id == chat_id, chats.c.user_id == user_id)
            .order_by(messages.c.id)
        ).all()
    return [{"role": r.role, "content": r.content, "error": bool(r.is_error)} for r in rows]


def delete_chat(user_id: int, chat_id: int) -> None:
    with engine().begin() as conn:
        conn.execute(delete(chats).where(chats.c.id == chat_id, chats.c.user_id == user_id))
