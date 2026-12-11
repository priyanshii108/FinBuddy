"""
mailer.py - Outgoing email for FinBuddy (verification, password reset, security alerts).

Two ways to send, configured in .env:

1. Brevo email API over HTTPS (use this on hosts that block SMTP ports, such as Render's
   free plan). Free up to 300 emails/day:

    BREVO_API_KEY=xkeysib-...
    SMTP_FROM=FinBuddy <you@gmail.com>   # sender; must be a verified sender in Brevo

2. SMTP (Gmail app passwords, Amazon SES, SendGrid, Mailgun, ...):

    SMTP_HOST=smtp.gmail.com
    SMTP_PORT=587                 # 587 = STARTTLS, 465 = implicit TLS
    SMTP_USERNAME=you@gmail.com
    SMTP_PASSWORD=your-app-password
    SMTP_FROM=FinBuddy <you@gmail.com>

Brevo is used when BREVO_API_KEY is set. If neither is configured and APP_ENV is not
"production", the email is written to the server log instead (development mode), so the
reset flow can be tested locally. Emails are sent on a background thread so response time
never reveals whether an account exists.
"""

import html
import json
import logging
import os
import smtplib
import ssl
import threading
import urllib.error
import urllib.request
from email.message import EmailMessage
from email.utils import parseaddr

logger = logging.getLogger("finbuddy.mailer")

BREVO_URL = "https://api.brevo.com/v3/smtp/email"


def brevo_configured() -> bool:
    return bool(os.getenv("BREVO_API_KEY", "").strip() and parseaddr(os.getenv("SMTP_FROM", ""))[1])


def smtp_configured() -> bool:
    """True when SMTP can actually be used (a username without its password doesn't count)."""
    host, sender = os.getenv("SMTP_HOST", "").strip(), os.getenv("SMTP_FROM", "").strip()
    user, password = os.getenv("SMTP_USERNAME", "").strip(), os.getenv("SMTP_PASSWORD", "").strip()
    return bool(host and sender and (not user or password))


def email_configured() -> bool:
    return brevo_configured() or smtp_configured()


def is_production() -> bool:
    return os.getenv("APP_ENV", "").strip().lower() == "production"


def _deliver_brevo(to: str, subject: str, text: str, html_body: str = None) -> None:
    """Send through Brevo's HTTPS API; raises on failure."""
    name, address = parseaddr(os.environ["SMTP_FROM"])
    payload = {
        "sender": {"email": address, **({"name": name} if name else {})},
        "to": [{"email": to}],
        "subject": subject,
        "textContent": text,
        # Keep reset/verification links verbatim; Brevo click-tracking rewrites URLs by default.
        "headers": {"X-Mailin-Track-Clicks": "0", "X-Mailin-Track-Opens": "0"},
    }
    if html_body:
        payload["htmlContent"] = html_body
    req = urllib.request.Request(BREVO_URL, data=json.dumps(payload).encode("utf-8"), method="POST", headers={
        "api-key": os.environ["BREVO_API_KEY"].strip(), "content-type": "application/json", "accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
    except urllib.error.HTTPError as e:  # include Brevo's reason (e.g. unverified sender) in the operator log
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"Brevo API returned {e.code}: {detail}") from None


def _deliver(to: str, subject: str, text: str, html_body: str = None) -> None:
    """Send synchronously; raises on failure."""
    if brevo_configured():
        return _deliver_brevo(to, subject, text, html_body)
    msg = EmailMessage()
    msg["From"] = os.environ["SMTP_FROM"]
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(text)
    if html_body:
        msg.add_alternative(html_body, subtype="html")

    host = os.environ["SMTP_HOST"]
    port = int(os.getenv("SMTP_PORT", "587"))
    user, password = os.getenv("SMTP_USERNAME", ""), os.getenv("SMTP_PASSWORD", "")
    context = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=context, timeout=20) as server:
            if user:
                server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=20) as server:
            server.starttls(context=context)
            if user:
                server.login(user, password)
            server.send_message(msg)


def _send_now(to: str, subject: str, text: str, html_body: str = None) -> None:
    try:
        _deliver(to, subject, text, html_body)
        logger.info("Sent '%s' email", subject)
    except Exception as e:  # logged for the operator only; never shown to users
        logger.error("Failed to send '%s' email: %s: %s", subject, type(e).__name__, e)


def send_email(to: str, subject: str, text: str, html_body: str = None) -> None:
    if email_configured():
        threading.Thread(target=_send_now, args=(to, subject, text, html_body), daemon=True).start()
    elif is_production():
        logger.error("Email is not configured; could not send '%s' email.", subject)
    else:
        logger.warning(
            "\n=============== DEVELOPMENT EMAIL (email not configured) ================\n"
            "To: %s\nSubject: %s\n\n%s\n"
            "==========================================================================", to, subject, text,
        )


def _html_email(heading: str, paragraphs: list, button: tuple = None, footer: str = "") -> str:
    """Simple, email-client-safe HTML layout (inline styles, no external assets)."""
    body = "".join(f'<p style="margin:0 0 14px;line-height:1.5">{html.escape(p)}</p>' for p in paragraphs)
    if button:
        label, url = button
        body += (f'<p style="margin:22px 0"><a href="{html.escape(url)}" style="background:#1F2937;color:#fff;'
                 f'padding:11px 20px;border-radius:8px;text-decoration:none;font-weight:600;display:inline-block">'
                 f'{html.escape(label)}</a></p>'
                 f'<p style="margin:0 0 14px;font-size:13px;color:#6B7280;word-break:break-all">'
                 f'Or paste this link into your browser:<br>{html.escape(url)}</p>')
    if footer:
        body += f'<p style="margin:18px 0 0;font-size:13px;color:#6B7280">{html.escape(footer)}</p>'
    return (
        '<!doctype html><html><body style="margin:0;background:#F7F7F8;font-family:Arial,Helvetica,sans-serif;color:#1F2937">'
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0"><tr><td align="center" style="padding:32px 16px">'
        '<table role="presentation" width="100%" style="max-width:520px;background:#fff;border:1px solid #E5E7EB;border-radius:12px">'
        '<tr><td style="padding:28px 28px 8px"><div style="font-weight:700;font-size:18px">₹ FinBuddy</div></td></tr>'
        f'<tr><td style="padding:8px 28px 28px"><h1 style="font-size:20px;margin:0 0 16px">{html.escape(heading)}</h1>{body}</td></tr>'
        '</table></td></tr></table></body></html>'
    )


def _hello(name: str) -> str:
    return f"Hello {name}," if name else "Hello,"


def send_password_reset(to: str, name: str, link: str, minutes_valid: int) -> None:
    paragraphs = [
        _hello(name),
        "We received a request to reset the password for your FinBuddy account.",
        f"This link works once and expires in {minutes_valid} minutes.",
    ]
    footer = "If you didn't request this, you can ignore this email — your password will not change."
    send_email(
        to, "Reset your FinBuddy password",
        "\n\n".join(paragraphs) + f"\n\nReset your password: {link}\n\n{footer}\n\n— FinBuddy",
        _html_email("Reset your password", paragraphs, ("Choose a new password", link), footer),
    )


def send_verification(to: str, name: str, link: str, hours_valid: int) -> None:
    paragraphs = [
        _hello(name),
        "Welcome to FinBuddy! Please confirm that this is your email address so we can keep your account secure "
        "and help you recover it if you ever forget your password.",
        f"This link expires in {hours_valid} hours.",
    ]
    footer = "If you didn't create a FinBuddy account, you can ignore this email."
    send_email(
        to, "Confirm your email for FinBuddy",
        "\n\n".join(paragraphs) + f"\n\nConfirm your email: {link}\n\n{footer}\n\n— FinBuddy",
        _html_email("Confirm your email", paragraphs, ("Confirm email address", link), footer),
    )


def send_password_changed(to: str, name: str, reset_page: str) -> None:
    paragraphs = [
        _hello(name),
        "The password for your FinBuddy account was just changed, and other devices were signed out.",
        "If this was you, no action is needed.",
    ]
    footer = "If you did NOT change your password, reset it immediately using “Forgot password?” on the sign-in page."
    send_email(
        to, "Your FinBuddy password was changed",
        "\n\n".join(paragraphs) + f"\n\n{footer}\n{reset_page}\n\n— FinBuddy",
        _html_email("Your password was changed", paragraphs, ("Open FinBuddy", reset_page), footer),
    )


def send_account_deleted(to: str, name: str) -> None:
    paragraphs = [
        _hello(name),
        "Your FinBuddy account and all of its data (budget details and chat history) have been permanently deleted.",
        "Thank you for using FinBuddy. You're welcome to create a new account at any time.",
    ]
    send_email(to, "Your FinBuddy account has been deleted", "\n\n".join(paragraphs) + "\n\n— FinBuddy",
               _html_email("Account deleted", paragraphs))


if __name__ == "__main__":
    # Check SMTP settings:  python mailer.py you@example.com
    import sys

    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    if len(sys.argv) != 2:
        sys.exit("Usage: python mailer.py <recipient-email>")
    if brevo_configured():
        print("Sending a test email via the Brevo API ...")
        try:
            _deliver(sys.argv[1], "FinBuddy test email", "Your FinBuddy email settings work. Password-reset emails will be delivered.")
        except Exception as e:
            sys.exit(f"Failed: {e}\nCheck BREVO_API_KEY, and that the SMTP_FROM address is a verified sender in Brevo.")
        sys.exit(f"Sent. Check the inbox (and spam folder) of {sys.argv[1]}.")
    if os.getenv("SMTP_USERNAME", "").strip() and not os.getenv("SMTP_PASSWORD", "").strip():
        sys.exit("SMTP_PASSWORD is empty in .env. For Gmail, create an App Password at "
                 "https://myaccount.google.com/apppasswords and paste it after SMTP_PASSWORD=")
    if not smtp_configured():
        sys.exit("SMTP is not configured: set SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD and SMTP_FROM in .env")
    print(f"Sending a test email via {os.getenv('SMTP_HOST')}:{os.getenv('SMTP_PORT', '587')} ...")
    try:
        _deliver(sys.argv[1], "FinBuddy test email", "Your FinBuddy email settings work. Password-reset emails will be delivered.")
    except smtplib.SMTPAuthenticationError:
        sys.exit("Login rejected. For Gmail, SMTP_PASSWORD must be a 16-character App Password "
                 "(https://myaccount.google.com/apppasswords), not your normal Gmail password, "
                 "and 2-Step Verification must be on.")
    except Exception as e:
        sys.exit(f"Failed: {type(e).__name__}: {e}")
    print(f"Sent. Check the inbox (and spam folder) of {sys.argv[1]}.")
