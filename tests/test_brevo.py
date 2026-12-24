"""Brevo transactional email client tests using an in-process mock transport."""

from __future__ import annotations

import json

import httpx
import pytest

from helios.brevo import (
    SIGN_IN_SUBJECT,
    BrevoClient,
    BrevoError,
    MagicLinkEmail,
    build_magic_link_payload,
    render_magic_link_html,
    render_magic_link_text,
)

FAKE_BREVO_KEY = "test-brevo-api-key-0001"
FAKE_SENDER = "no-reply@example.test"


def _sample_email(**overrides: object) -> MagicLinkEmail:
    fields: dict[str, object] = {
        "to_email": "alice@example.test",
        "username": "alice",
        "magic_link": "http://localhost:5173/auth/callback?token=abc_123",
        "expires_minutes": 15,
    }
    fields.update(overrides)
    return MagicLinkEmail(**fields)  # type: ignore[arg-type]


def test_payload_and_rendered_bodies_include_link_and_escape_html():
    email = _sample_email(username="a<b>", magic_link='http://x.test/auth?token="a&b"<c>')

    payload = build_magic_link_payload(
        email, sender_email=FAKE_SENDER, sender_name="Helios"
    )

    assert payload["sender"] == {"email": FAKE_SENDER, "name": "Helios"}
    assert payload["to"] == [{"email": "alice@example.test", "name": "a<b>"}]
    assert payload["subject"] == SIGN_IN_SUBJECT
    assert "expires in 15 minutes" in payload["textContent"]
    assert payload["textContent"] == render_magic_link_text(email)
    assert payload["htmlContent"] == render_magic_link_html(email)
    assert "&lt;b&gt;" in payload["htmlContent"]
    assert "<b>" not in payload["htmlContent"]
    assert "&quot;a&amp;b&quot;" in payload["htmlContent"]
    assert "a<b>" not in payload["htmlContent"]


def test_send_magic_link_posts_to_brevo_with_api_key_header():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json={"messageId": "msg-1"})

    transport = httpx.MockTransport(handler)
    email = _sample_email()
    with BrevoClient(
        api_key=FAKE_BREVO_KEY,
        sender_email=FAKE_SENDER,
        transport=transport,
    ) as client:
        client.send_magic_link(email)

    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.brevo.com/v3/smtp/email"
    assert request.headers["api-key"] == FAKE_BREVO_KEY
    assert request.headers["content-type"] == "application/json"
    body = json.loads(request.content.decode("utf-8"))
    assert body == build_magic_link_payload(
        email, sender_email=FAKE_SENDER, sender_name="Helios"
    )


def test_send_magic_link_raises_redacted_error_on_http_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"message": f"invalid api key {FAKE_BREVO_KEY} in header"},
        )

    with BrevoClient(
        api_key=FAKE_BREVO_KEY,
        sender_email=FAKE_SENDER,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(BrevoError) as excinfo:
            client.send_magic_link(_sample_email())

    error = excinfo.value
    assert error.status_code == 401
    assert "***" in error.message
    assert FAKE_BREVO_KEY not in error.message
    assert FAKE_BREVO_KEY not in str(error)


def test_send_magic_link_redacts_transport_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"connection refused for key {FAKE_BREVO_KEY}", request=request)

    with BrevoClient(
        api_key=FAKE_BREVO_KEY,
        sender_email=FAKE_SENDER,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(BrevoError) as excinfo:
            client.send_magic_link(_sample_email())

    error = excinfo.value
    assert error.status_code is None
    assert "ConnectError" in error.message
    assert FAKE_BREVO_KEY not in error.message
    assert FAKE_BREVO_KEY not in str(error)


def test_client_rejects_empty_credentials():
    with pytest.raises(ValueError):
        BrevoClient(api_key="   ", sender_email=FAKE_SENDER)
    with pytest.raises(ValueError):
        BrevoClient(api_key=FAKE_BREVO_KEY, sender_email="  ")
