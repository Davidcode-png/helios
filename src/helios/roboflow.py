"""Roboflow Serverless hosted VLM client (POST /infer/lmm, one image per request)."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from PIL import Image

from helios import config
from helios.media import blank_image, encode_png_base64

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_MESSAGE_CHARS = 300


class RoboflowError(RuntimeError):
    """Failed Roboflow call. ``status_code`` is None for network/configuration errors."""

    def __init__(self, status_code: int | None, message: str):
        self.status_code = status_code
        self.message = message
        prefix = (
            f"Roboflow request failed (HTTP {status_code})"
            if status_code
            else "Roboflow request failed"
        )
        super().__init__(f"{prefix}: {message}")


@dataclass(frozen=True)
class LMMResponse:
    """One successful hosted VLM call."""

    text: str
    model_id: str
    inference_id: str | None
    provider_time_s: float | None
    processing_time_s: float | None
    wall_s: float
    image_size: tuple[int, int] | None
    attempts: int = 1

    @property
    def execution_seconds(self) -> float | None:
        """Provider-reported execution time: x-processing-time header, else body ``time``."""
        return (
            self.processing_time_s if self.processing_time_s is not None else self.provider_time_s
        )


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _error_message(response: httpx.Response, api_key: str) -> str:
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        if "message" in data:
            message = str(data["message"])
        elif "detail" in data:
            message = str(data["detail"])
        else:
            message = str(data)
    else:
        message = response.text
    message = message.replace(api_key, "***") if api_key else message
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[:MAX_MESSAGE_CHARS] + "..."
    return message


class RoboflowClient:
    """Thin httpx client for ``POST {base_url}/infer/lmm``.

    The API key is read from ``api_key`` or, if omitted, ``ROBOFLOW_API_KEY`` (with ``.env`` loaded on
    first use). It is only sent in the ``Authorization`` header and redacted from error messages.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model_id: str | None = None,
        timeout_s: float = 60.0,
        max_attempts: int = 3,
        backoff_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._api_key = api_key
        self.base_url = (base_url or config.ROBOFLOW_BASE_URL).rstrip("/")
        self.model_id = model_id or config.ROBOFLOW_VLM_MODEL
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self._sleep = sleep
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport)

    def _key(self) -> str:
        if not self._api_key:
            config.load_env()
            self._api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not self._api_key:
            raise RoboflowError(
                None, "ROBOFLOW_API_KEY is not set; add it to .env or the environment"
            )
        return self._api_key

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> RoboflowClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def lmm(
        self,
        image: Image.Image | None,
        prompt: str,
        *,
        model_id: str | None = None,
        max_new_tokens: int = config.VLM_MAX_NEW_TOKENS,
    ) -> LMMResponse:
        """Ask the hosted VLM about one image (``None`` sends a blank image: text-only use).

        The serverless endpoint accepts a single image per request; a list of images returns HTTP 500.
        Retries idempotently on 408/429/5xx and transport errors (failed requests are not billed).
        """
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        key = self._key()
        model = model_id or self.model_id
        payload = {
            "model_id": model,
            "image": {"type": "base64", "value": encode_png_base64(image or blank_image())},
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
        }
        headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}

        for attempt in range(1, self.max_attempts + 1):
            started = time.perf_counter()
            try:
                response = self._http.post("/infer/lmm", json=payload, headers=headers)
            except httpx.TransportError as exc:
                if attempt >= self.max_attempts:
                    raise RoboflowError(None, f"{type(exc).__name__}: {exc}") from None
                self._sleep(self.backoff_s * 2 ** (attempt - 1))
                continue
            wall_s = time.perf_counter() - started
            if response.status_code == 200:
                return self._parse(response, model, wall_s, attempt, key)
            if response.status_code in RETRYABLE_STATUS and attempt < self.max_attempts:
                self._sleep(self.backoff_s * 2 ** (attempt - 1))
                continue
            raise RoboflowError(response.status_code, _error_message(response, key))
        raise AssertionError("unreachable")

    @staticmethod
    def _parse(
        response: httpx.Response, model: str, wall_s: float, attempt: int, key: str
    ) -> LMMResponse:
        try:
            data = response.json()
        except ValueError:
            raise RoboflowError(200, "response body is not JSON") from None
        text = data.get("response") if isinstance(data, dict) else None
        if not isinstance(text, str):
            raise RoboflowError(200, "response JSON has no string 'response' field")
        size = data.get("image")
        image_size = (
            (int(size["width"]), int(size["height"]))
            if isinstance(size, dict) and "width" in size and "height" in size
            else None
        )
        header_time = _optional_float(response.headers.get("x-processing-time"))
        inference_id = data.get("inference_id")
        return LMMResponse(
            text=text,
            model_id=response.headers.get("x-model-id") or model,
            inference_id=str(inference_id) if inference_id is not None else None,
            provider_time_s=_optional_float(data.get("time")),
            processing_time_s=header_time,
            wall_s=wall_s,
            image_size=image_size,
            attempts=attempt,
        )
