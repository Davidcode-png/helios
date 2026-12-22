"""Google AI Studio (Gemini API) generateContent client for the controller LLM."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from helios import config

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high"})
MAX_MESSAGE_CHARS = 300


class GeminiError(RuntimeError):
    """Failed Gemini call. ``status_code`` is None for network/configuration errors."""

    def __init__(self, status_code: int | None, message: str):
        self.status_code = status_code
        self.message = message
        prefix = (
            f"Gemini request failed (HTTP {status_code})"
            if status_code
            else "Gemini request failed"
        )
        super().__init__(f"{prefix}: {message}")


@dataclass(frozen=True)
class GeminiResponse:
    """One successful ``generateContent`` call."""

    text: str
    model_id: str
    response_id: str | None
    finish_reason: str | None
    prompt_tokens: int
    candidate_tokens: int
    thought_tokens: int
    total_tokens: int
    wall_s: float
    attempts: int = 1

    @property
    def output_tokens(self) -> int:
        """Billable output tokens: candidates plus thinking tokens (priced as output)."""
        return self.candidate_tokens + self.thought_tokens


def _error_message(response: httpx.Response, api_key: str) -> str:
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        error = data["error"]
        message = str(error.get("message") or error)
        if error.get("status"):
            message = f"{error['status']}: {message}"
    elif isinstance(data, dict) and "message" in data:
        message = str(data["message"])
    else:
        message = response.text
    message = message.replace(api_key, "***") if api_key else message
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[:MAX_MESSAGE_CHARS] + "..."
    return message


def _token_count(usage: Mapping[str, Any], key: str) -> int:
    value = usage.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def _extract_text(data: Mapping[str, Any]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = data.get("promptFeedback")
        reason = feedback.get("blockReason") if isinstance(feedback, Mapping) else None
        raise GeminiError(200, f"response has no candidates (blockReason={reason!r})")
    candidate = candidates[0]
    finish_reason = candidate.get("finishReason") if isinstance(candidate, Mapping) else None
    content = candidate.get("content") if isinstance(candidate, Mapping) else None
    parts = content.get("parts") if isinstance(content, Mapping) else None
    texts = [
        part["text"]
        for part in (parts if isinstance(parts, list) else [])
        if isinstance(part, Mapping)
        and isinstance(part.get("text"), str)
        and not part.get("thought")
    ]
    if not texts:
        raise GeminiError(200, f"response has no text parts (finishReason={finish_reason!r})")
    return "".join(texts)


class GeminiClient:
    """Thin httpx client for ``POST /v1beta/models/{model}:generateContent``.

    The API key is read from ``api_key`` or, if omitted, ``GEMINI_API_KEY`` (with ``.env`` loaded on
    first use). It is sent only in the ``x-goog-api-key`` header and redacted from error messages.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
        max_attempts: int = 3,
        backoff_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._api_key = api_key
        self.base_url = (base_url or config.GEMINI_BASE_URL).rstrip("/")
        self.model = model or config.GEMINI_MODEL
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport)

    def _key(self) -> str:
        if not self._api_key:
            config.load_env()
            self._api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not self._api_key:
            raise GeminiError(None, "GEMINI_API_KEY is not set; add it to .env or the environment")
        return self._api_key

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> GeminiClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def generate(
        self,
        contents: Sequence[Mapping[str, Any]],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = config.CONTROLLER_MAX_OUTPUT_TOKENS,
        response_schema: Mapping[str, Any] | None = None,
        thinking_level: str | None = None,
    ) -> GeminiResponse:
        """One ``generateContent`` call; retries 429/5xx and transport errors (failed calls are free)."""
        if not contents:
            raise ValueError("contents must not be empty")
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be >= 1")
        if thinking_level is not None and thinking_level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {sorted(THINKING_LEVELS)}")
        key = self._key()
        model_id = model or self.model
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if response_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = dict(response_schema)
        if thinking_level is not None:
            generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}
        payload: dict[str, Any] = {
            "contents": list(contents),
            "generationConfig": generation_config,
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        headers = {"x-goog-api-key": key, "Accept": "application/json"}
        path = f"/v1beta/models/{model_id}:generateContent"

        for attempt in range(1, self.max_attempts + 1):
            started = time.perf_counter()
            try:
                response = self._http.post(path, json=payload, headers=headers)
            except httpx.TransportError as exc:
                if attempt >= self.max_attempts:
                    message = f"{type(exc).__name__}: {exc}".replace(key, "***")
                    raise GeminiError(None, message) from None
                self._sleep(self.backoff_s * 2 ** (attempt - 1))
                continue
            wall_s = time.perf_counter() - started
            if response.status_code == 200:
                return _parse_response(response, model_id, wall_s, attempt)
            if response.status_code in RETRYABLE_STATUS and attempt < self.max_attempts:
                self._sleep(self.backoff_s * 2 ** (attempt - 1))
                continue
            raise GeminiError(response.status_code, _error_message(response, key))
        raise AssertionError("unreachable")


def _parse_response(
    response: httpx.Response, model: str, wall_s: float, attempt: int
) -> GeminiResponse:
    try:
        data = response.json()
    except ValueError:
        raise GeminiError(200, "response body is not JSON") from None
    if not isinstance(data, dict):
        raise GeminiError(200, "response body is not a JSON object")
    text = _extract_text(data)
    usage = data.get("usageMetadata")
    usage = usage if isinstance(usage, Mapping) else {}
    candidate = data["candidates"][0]
    finish_reason = candidate.get("finishReason") if isinstance(candidate, Mapping) else None
    response_id = data.get("responseId")
    return GeminiResponse(
        text=text,
        model_id=str(data.get("modelVersion") or model),
        response_id=str(response_id) if response_id is not None else None,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        prompt_tokens=_token_count(usage, "promptTokenCount"),
        candidate_tokens=_token_count(usage, "candidatesTokenCount"),
        thought_tokens=_token_count(usage, "thoughtsTokenCount"),
        total_tokens=_token_count(usage, "totalTokenCount"),
        wall_s=wall_s,
        attempts=attempt,
    )
