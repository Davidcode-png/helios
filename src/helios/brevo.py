"""Brevo transactional email client for Helios magic-link sign-in emails.

Brevo's transactional endpoint is ``POST /v3/smtp/email`` authenticated with an ``api-key``
header. The API key is held only in memory, sent only in that header, and redacted from error
messages so it never leaks into logs or failed-run records.
"""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)

BREVO_BASE_URL = "https://api.brevo.com"
BREVO_EMAIL_PATH = "/v3/smtp/email"
MAX_MESSAGE_CHARS = 300

SIGN_IN_SUBJECT = "Your Helios sign-in link"

SIGN_IN_TEXT_TEMPLATE = """Hi {username},

Use this single-use link to sign in to Helios:

{magic_link}

The link expires in {expires_minutes} minutes. If you didn't request it, you can ignore this email.
"""

SIGN_IN_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
  <body style="margin:0;padding:24px;background:#fff9fb;color:#252627;font-family:Oxygen,'Segoe UI',Arial,sans-serif;">
    <table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="max-width:520px;margin:0 auto;background:#ffffff;border:1px solid #d3d4d9;border-radius:16px;">
      <tr>
        <td style="padding:28px 28px 8px;font-size:24px;font-weight:700;letter-spacing:-0.01em;">
          Sign in to Helios
        </td>
      </tr>
      <tr>
        <td style="padding:0 28px 16px;font-size:14px;line-height:1.6;color:#35373a;">
          Hi {username}, use the button below to finish signing in. This link can be used once
          and expires in {expires_minutes} minutes.
        </td>
      </tr>
      <tr>
        <td style="padding:0 28px 20px;">
          <a href="{magic_link}" style="display:inline-block;padding:12px 20px;border-radius:12px;background:#252627;color:#fff9fb;font-weight:700;text-decoration:none;">
            Sign in to Helios
          </a>
        </td>
      </tr>
      <tr>
        <td style="padding:0 28px 24px;font-size:12px;line-height:1.6;color:#63666a;">
          If the button doesn't work, paste this link into your browser:<br />
          <span style="word-break:break-all;color:#2f6178;">{magic_link}</span>
        </td>
      </tr>
      <tr>
        <td style="padding:16px 28px;border-top:1px solid #d3d4d9;font-size:12px;color:#63666a;">
          Didn't request this email? You can safely ignore it.
        </td>
      </tr>
    </table>
  </body>
</html>
"""


class BrevoError(RuntimeError):
    """Failed Brevo call. ``status_code`` is None for network/configuration errors."""

    def __init__(self, status_code: int | None, message: str):
        self.status_code = status_code
        self.message = message
        prefix = (
            f"Brevo request failed (HTTP {status_code})"
            if status_code
            else "Brevo request failed"
        )
        super().__init__(f"{prefix}: {message}")


@dataclass(frozen=True)
class MagicLinkEmail:
    """One magic-link sign-in email to deliver through Brevo."""

    to_email: str
    username: str
    magic_link: str
    expires_minutes: int


def _redact(value: str, secret: str) -> str:
    if secret:
        return value.replace(secret, "***")
    return value


def _error_message(response: httpx.Response, api_key: str) -> str:
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        message = str(data.get("message") or data.get("error") or data)
    else:
        message = response.text
    message = _redact(message, api_key)
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[:MAX_MESSAGE_CHARS] + "..."
    return message


def render_magic_link_text(email: MagicLinkEmail) -> str:
    """Plain-text fallback body for a magic-link sign-in email."""
    return SIGN_IN_TEXT_TEMPLATE.format(
        username=email.username,
        magic_link=email.magic_link,
        expires_minutes=email.expires_minutes,
    )


def render_magic_link_html(email: MagicLinkEmail) -> str:
    """Inline-styled solid-colour HTML body for a magic-link sign-in email."""
    return SIGN_IN_HTML_TEMPLATE.format(
        username=html.escape(email.username),
        magic_link=html.escape(email.magic_link, quote=True),
        expires_minutes=email.expires_minutes,
    )


def build_magic_link_payload(email: MagicLinkEmail, *, sender_email: str, sender_name: str) -> dict:
    """Build the Brevo ``/v3/smtp/email`` JSON payload."""
    return {
        "sender": {"email": sender_email, "name": sender_name},
        "to": [{"email": email.to_email, "name": email.username}],
        "subject": SIGN_IN_SUBJECT,
        "htmlContent": render_magic_link_html(email),
        "textContent": render_magic_link_text(email),
    }


class BrevoClient:
    """Thin synchronous httpx client for Brevo transactional email."""

    def __init__(
        self,
        api_key: str,
        sender_email: str,
        sender_name: str = "Helios",
        *,
        base_url: str = BREVO_BASE_URL,
        timeout_s: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ):
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        if not sender_email.strip():
            raise ValueError("sender_email must not be empty")
        self._api_key = api_key.strip()
        self.sender_email = sender_email.strip()
        self.sender_name = sender_name.strip() or "Helios"
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> BrevoClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def send_magic_link(self, email: MagicLinkEmail) -> None:
        """Send one magic-link sign-in email; raises :class:`BrevoError` on failure."""
        payload = build_magic_link_payload(
            email, sender_email=self.sender_email, sender_name=self.sender_name
        )
        headers = {"api-key": self._api_key, "Content-Type": "application/json"}
        try:
            response = self._http.post(BREVO_EMAIL_PATH, json=payload, headers=headers)
        except httpx.TransportError as exc:
            raise BrevoError(None, f"{type(exc).__name__}: {_redact(str(exc), self._api_key)}") from None
        if 200 <= response.status_code < 300:
            return
        raise BrevoError(response.status_code, _error_message(response, self._api_key))
