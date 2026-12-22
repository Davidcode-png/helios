from __future__ import annotations

import json
import os

import httpx
import pytest

from helios import config
from helios.gemini import GeminiClient, GeminiError

CONTENTS = [{"role": "user", "parts": [{"text": "Reply with only the word pong."}]}]
SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["final"]}},
    "required": ["action"],
}


def _ok_body(
    text: str = "pong",
    *,
    prompt: int | None = 14,
    candidates: int | None = 1,
    thoughts: int | None = None,
    total: int | None = None,
    finish: str | None = "STOP",
    model: str | None = "gemini-3.5-flash-lite",
) -> dict:
    usage: dict = {}
    if prompt is not None:
        usage["promptTokenCount"] = prompt
    if candidates is not None:
        usage["candidatesTokenCount"] = candidates
    if thoughts is not None:
        usage["thoughtsTokenCount"] = thoughts
    if total is not None:
        usage["totalTokenCount"] = total
    candidate: dict = {"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}
    if finish is not None:
        candidate["finishReason"] = finish
    body: dict = {"candidates": [candidate], "responseId": "resp-1"}
    if usage:
        body["usageMetadata"] = usage
    if model is not None:
        body["modelVersion"] = model
    return body


def _client(handler, **kwargs) -> GeminiClient:
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("sleep", lambda _: None)
    return GeminiClient(transport=httpx.MockTransport(handler), **kwargs)


def test_generate_posts_payload_parses_response_and_redacts_key_from_url():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["header"] = request.headers.get("x-goog-api-key")
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_ok_body('{"ok": true}', thoughts=7, total=22))

    with _client(handler) as client:
        response = client.generate(
            CONTENTS,
            system_instruction="You are a terse assistant.",
            max_output_tokens=256,
            response_schema=SCHEMA,
            thinking_level="minimal",
        )

    assert seen["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:generateContent"
    )
    assert seen["header"] == "test-key"
    assert seen["auth"] is None
    assert "test-key" not in seen["url"]
    body = seen["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "You are a terse assistant."}]}
    assert body["contents"] == CONTENTS
    assert body["generationConfig"] == {
        "temperature": 0.0,
        "maxOutputTokens": 256,
        "responseMimeType": "application/json",
        "responseSchema": SCHEMA,
        "thinkingConfig": {"thinkingLevel": "minimal"},
    }

    assert response.text == '{"ok": true}'
    assert response.model_id == "gemini-3.5-flash-lite"
    assert response.response_id == "resp-1"
    assert response.finish_reason == "STOP"
    assert response.prompt_tokens == 14
    assert response.candidate_tokens == 1
    assert response.thought_tokens == 7
    assert response.total_tokens == 22
    assert response.output_tokens == 8
    assert response.attempts == 1
    assert response.wall_s >= 0.0


def test_optional_fields_are_omitted_and_missing_usage_is_zero():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "pong"}]}}],
            },
        )

    with _client(handler) as client:
        response = client.generate(CONTENTS, model="gemini-3.1-flash-lite")

    body = seen["body"]
    assert "systemInstruction" not in body
    assert body["generationConfig"] == {
        "temperature": 0.0,
        "maxOutputTokens": config.CONTROLLER_MAX_OUTPUT_TOKENS,
    }
    assert response.text == "pong"
    assert response.model_id == "gemini-3.1-flash-lite"
    assert response.response_id is None
    assert response.finish_reason is None
    assert response.prompt_tokens == 0
    assert response.candidate_tokens == 0
    assert response.thought_tokens == 0
    assert response.total_tokens == 0
    assert response.output_tokens == 0


def test_thought_parts_are_not_returned_as_text():
    def handler(request: httpx.Request) -> httpx.Response:
        body = _ok_body("")
        body["candidates"][0]["content"]["parts"] = [
            {"text": "internal reasoning", "thought": True},
            {"text": '{"action": "final"}'},
        ]
        return httpx.Response(200, json=body)

    with _client(handler) as client:
        response = client.generate(CONTENTS)
    assert response.text == '{"action": "final"}'


def test_retries_retryable_statuses_and_transport_errors():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(
                503,
                json={
                    "error": {
                        "code": 503,
                        "message": "This model is currently experiencing high demand.",
                        "status": "UNAVAILABLE",
                    }
                },
            )
        if len(calls) == 2:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, json=_ok_body("ok"))

    with _client(handler, max_attempts=3, backoff_s=0.5, sleep=sleeps.append) as client:
        response = client.generate(CONTENTS)
    assert response.text == "ok"
    assert response.attempts == 3
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


def test_retry_exhaustion_raises_after_last_attempt():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            503,
            json={
                "error": {
                    "code": 503,
                    "message": "This model is currently experiencing high demand.",
                    "status": "UNAVAILABLE",
                }
            },
        )

    with _client(handler, max_attempts=3, backoff_s=0.25, sleep=sleeps.append) as client:
        with pytest.raises(GeminiError) as info:
            client.generate(CONTENTS)
    assert info.value.status_code == 503
    assert info.value.message == "UNAVAILABLE: This model is currently experiencing high demand."
    assert len(calls) == 3
    assert sleeps == [0.25, 0.5]


def test_client_errors_are_not_retried_and_api_key_is_redacted():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": "API key test-key is not valid.",
                    "status": "INVALID_ARGUMENT",
                }
            },
        )

    with _client(handler) as client:
        with pytest.raises(GeminiError) as info:
            client.generate(CONTENTS)
    assert info.value.status_code == 400
    assert "test-key" not in str(info.value)
    assert "***" in info.value.message
    assert info.value.message.startswith("INVALID_ARGUMENT: ")
    assert len(calls) == 1


def test_malformed_success_bodies_are_reported():
    def not_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    def blocked(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    def no_text(request: httpx.Request) -> httpx.Response:
        body = _ok_body("", finish="SAFETY")
        body["candidates"][0]["content"]["parts"] = []
        return httpx.Response(200, json=body)

    with _client(not_json) as client:
        with pytest.raises(GeminiError, match="not JSON") as info:
            client.generate(CONTENTS)
    assert info.value.status_code == 200

    with _client(blocked) as client:
        with pytest.raises(GeminiError, match=r"no candidates.*SAFETY") as info:
            client.generate(CONTENTS)
    assert info.value.status_code == 200

    with _client(no_text) as client:
        with pytest.raises(GeminiError, match=r"no text parts.*SAFETY") as info:
            client.generate(CONTENTS)
    assert info.value.status_code == 200


def test_missing_api_key_raises_before_any_request(monkeypatch, tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent without an API key")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    with _client(handler, api_key="") as client:
        with pytest.raises(GeminiError, match="GEMINI_API_KEY is not set") as info:
            client.generate(CONTENTS)
    assert info.value.status_code is None


def test_env_file_key_is_used_when_no_key_argument(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["header"] = request.headers.get("x-goog-api-key")
        return httpx.Response(200, json=_ok_body("ok"))

    try:
        with GeminiClient(transport=httpx.MockTransport(handler)) as client:
            client.generate(CONTENTS)
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
    assert seen["header"] == "file-key"


def test_invalid_arguments_are_rejected_before_any_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(ValueError, match="max_attempts"):
        GeminiClient(api_key="k", max_attempts=0)
    with _client(handler) as client:
        with pytest.raises(ValueError, match="contents"):
            client.generate([])
        with pytest.raises(ValueError, match="temperature"):
            client.generate(CONTENTS, temperature=-0.1)
        with pytest.raises(ValueError, match="max_output_tokens"):
            client.generate(CONTENTS, max_output_tokens=0)
        with pytest.raises(ValueError, match="thinking_level"):
            client.generate(CONTENTS, thinking_level="extreme")
