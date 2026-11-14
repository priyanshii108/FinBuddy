"""
auth.py - Account security for FinBuddy.

- Passwords: Argon2id (argon2-cffi, OWASP's first recommendation). Older PBKDF2-SHA256
  hashes are still accepted and transparently upgraded to Argon2id at the next sign-in.
- Brute-force protection: an account is locked for 15 minutes after 5 failed attempts.
- Sessions: 256-bit random tokens; only their SHA-256 hashes are stored. Sessions last
  30 days and are revoked on sign-out or password reset.
- Password reset: single-use, 30-minute tokens (hashed at rest), max 3 emails per hour,
  and responses never reveal whether an email is registered.
- Email verification: single-use 24-hour links (hashed at rest).
- Rate limits per IP address for sign-up, sign-in and reset requests (on top of the
  per-account limits), to slow down automated abuse.
- Google accounts: identity is verified by Google through Streamlit's st.login().
"""

import base64
import hashlib
import hmac
import re
import secrets
from typing import Dict, Optional, Tuple

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from sqlalchemy.exc import IntegrityError

import db

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128
SESSION_TTL_SECONDS = 30 * 24 * 3600
LOGIN_TICKET_TTL_SECONDS = 60
RESET_TTL_SECONDS = 30 * 60
RESET_MAX_PER_HOUR = 3
VERIFY_TTL_SECONDS = 24 * 3600
VERIFY_MAX_PER_HOUR = 3
# Per-IP limits: (max events, window seconds). Generous, because many users can share one IP.
IP_LIMITS = {
    "signup": (10, 3600),
    "login": (60, 15 * 60),
    "reset": (10, 3600),
}
LOCKOUT_THRESHOLD = 5
LOCKOUT_WINDOW_SECONDS = 15 * 60

_hasher = PasswordHasher()  # Argon2id with RFC 9106 recommended parameters
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_COMMON_PASSWORDS = {
    "password", "password1", "password123", "12345678", "123456789", "1234567890", "qwerty123",
    "qwertyuiop", "iloveyou", "11111111", "00000000", "abcd1234", "letmein1", "welcome1", "admin123",
    "india123", "passw0rd",
}


class AuthError(ValueError):
    """Raised with a user-facing message when an account operation fails."""


# ---------------------------------------------------------
# Password hashing
# ---------------------------------------------------------
def hash_password(password: str) -> str:
    return _hasher.hash(password)


def _verify_legacy_pbkdf2(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt_b64, hash_b64 = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(hash_b64)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, expected)


def verify_password(password: str, stored: Optional[str]) -> bool:
    if not stored:
        return False
    if stored.startswith("pbkdf2_sha256$"):
        return _verify_legacy_pbkdf2(password, stored)
    try:
        return _hasher.verify(stored, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(stored: str) -> bool:
    if not stored or not stored.startswith("$argon2"):
        return True
    try:
        return _hasher.check_needs_rehash(stored)
    except InvalidHashError:
        return True


_DUMMY_HASH = _hasher.hash(secrets.token_urlsafe(16))


def validate_new_password(password: str, email: str = "") -> None:
    password = password or ""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise AuthError(f"Password must be at most {MAX_PASSWORD_LENGTH} characters.")
    lowered = password.lower()
    local_part = db.normalize_email(email).split("@")[0]
    if lowered in _COMMON_PASSWORDS or (local_part and len(local_part) >= 4 and lowered == local_part):
        raise AuthError("This password is too easy to guess. Please choose a stronger one.")


# ---------------------------------------------------------
# Accounts
# ---------------------------------------------------------
def check_ip_limit(action: str, ip: Optional[str]) -> None:
    if not ip:
        return
    limit, window = IP_LIMITS[action]
    if not db.rate_limit_hit(f"{action}-ip:{ip}", limit, window):
        raise AuthError("Too many requests from your network. Please wait a while and try again.")


def register(email: str, password: str, name: str = "", ip: Optional[str] = None) -> Dict:
    check_ip_limit("signup", ip)
    email = db.normalize_email(email)
    if not _EMAIL_RE.match(email) or len(email) > 320:
        raise AuthError("Please enter a valid email address.")
    validate_new_password(password, email)
    existing = db.get_user_by_email(email)
    if existing:
        if existing.get("password_hash") is None:
            raise AuthError("This email is registered with Google. Please use “Continue with Google”.")
        raise AuthError("An account with this email already exists. Please sign in.")
    try:
        return db.create_user(email, (name or "")[:200], hash_password(password))
    except IntegrityError:
        raise AuthError("An account with this email already exists. Please sign in.")


def lockout_remaining_seconds(email: str) -> int:
    attempts = db.recent_failed_logins(email, LOCKOUT_WINDOW_SECONDS)
    if len(attempts) < LOCKOUT_THRESHOLD:
        return 0
    unlock_at = attempts[-LOCKOUT_THRESHOLD] + LOCKOUT_WINDOW_SECONDS
    return max(0, unlock_at - db._now())


def authenticate(email: str, password: str, ip: Optional[str] = None) -> Dict:
    check_ip_limit("login", ip)
    email = db.normalize_email(email)
    remaining = lockout_remaining_seconds(email)
    if remaining:
        minutes = max(1, -(-remaining // 60))
        raise AuthError(f"Too many failed attempts. Please try again in {minutes} minute{'s' if minutes > 1 else ''}, "
                        "or reset your password.")
    user = db.get_user_by_email(email)
    if user and user.get("password_hash") is None:
        raise AuthError("This account uses Google sign-in. Please use “Continue with Google”.")
    if not user:
        verify_password(password or "", _DUMMY_HASH)  # equalise timing so unknown emails can't be detected
        db.record_failed_login(email)
        raise AuthError("Incorrect email or password.")
    if not verify_password(password or "", user["password_hash"]):
        db.record_failed_login(email)
        raise AuthError("Incorrect email or password.")
    db.clear_failed_logins(email)
    if needs_rehash(user["password_hash"]):
        db.set_password_hash(user["id"], hash_password(password))
    return user


# ---------------------------------------------------------
# Sessions and one-time sign-in tickets
# ---------------------------------------------------------
def new_token() -> str:
    return secrets.token_urlsafe(32)  # 256 bits


def issue_login_ticket(user_id: int, device_id: str) -> str:
    """Short-lived, single-use ticket that the /auth/complete route exchanges for a session cookie."""
    if not device_id:
        raise AuthError("Your browser did not accept FinBuddy's cookies. Please enable cookies and try again.")
    ticket = new_token()
    db.create_login_ticket(user_id, ticket, device_id, LOGIN_TICKET_TTL_SECONDS)
    return ticket


def start_session(user_id: int, user_agent: str = "") -> str:
    token = new_token()
    db.create_session(user_id, token, SESSION_TTL_SECONDS, user_agent)
    return token


# ---------------------------------------------------------
# Password reset
# ---------------------------------------------------------
def request_password_reset(email: str, ip: Optional[str] = None) -> Optional[Tuple[Dict, str]]:
    """
    Create a reset token if the email belongs to a password account and the hourly
    limit isn't exceeded. Returns (user, token) to email, or None. Callers must show the
    same message either way so registered emails can't be discovered.
    Raises AuthError only for the per-IP limit (which does not depend on the email).
    """
    check_ip_limit("reset", ip)
    user = db.get_user_by_email(email)
    if not user or user.get("password_hash") is None:
        return None
    if db.count_recent_resets(user["id"], 3600) >= RESET_MAX_PER_HOUR:
        return None
    token = new_token()
    db.create_password_reset(user["id"], token, RESET_TTL_SECONDS)
    return user, token


def reset_password(token: str, new_password: str) -> Dict:
    user_id = db.get_valid_reset(token)
    if not user_id:
        raise AuthError("This reset link is invalid or has expired. Please request a new one.")
    user = db.get_user(user_id)
    validate_new_password(new_password, user["email"])
    if not db.complete_password_reset(token, hash_password(new_password)):
        raise AuthError("This reset link is invalid or has expired. Please request a new one.")
    return user


# ---------------------------------------------------------
# Email verification
# ---------------------------------------------------------
def issue_email_verification(user: Dict) -> Optional[str]:
    """New verification token for an unverified user (None if already verified or rate-limited)."""
    if user.get("email_verified_at"):
        return None
    if not db.rate_limit_hit(f"verify-user:{user['id']}", VERIFY_MAX_PER_HOUR, 3600):
        return None
    token = new_token()
    db.create_email_verification(user["id"], token, VERIFY_TTL_SECONDS)
    return token


def verify_email(token: str) -> Dict:
    user_id = db.complete_email_verification(token or "")
    if not user_id:
        raise AuthError("This verification link is invalid or has expired. Sign in and request a new one.")
    return db.get_user(user_id)


# ---------------------------------------------------------
# Account settings
# ---------------------------------------------------------
def change_password(user_id: int, current_password: str, new_password: str, keep_session_token: Optional[str]) -> Dict:
    """Change password (requires the current one) and sign out every other device."""
    user = db.get_user(user_id)
    if not user or user.get("password_hash") is None:
        raise AuthError("This account signs in with Google, so it has no FinBuddy password.")
    if not verify_password(current_password or "", user["password_hash"]):
        raise AuthError("Your current password is incorrect.")
    if current_password == new_password:
        raise AuthError("The new password must be different from the current one.")
    validate_new_password(new_password, user["email"])
    db.set_password_hash(user_id, hash_password(new_password))
    db.revoke_other_sessions(user_id, keep_session_token)
    return user


def delete_account(user_id: int, password: Optional[str], confirmation: str) -> Dict:
    """Permanently delete the account. Requires typing DELETE, plus the password for password accounts."""
    user = db.get_user(user_id)
    if not user:
        raise AuthError("Account not found.")
    if (confirmation or "").strip() != "DELETE":
        raise AuthError("Type DELETE (in capital letters) to confirm.")
    if user.get("password_hash") is not None and not verify_password(password or "", user["password_hash"]):
        raise AuthError("Your password is incorrect.")
    db.delete_user(user_id)
    return user
