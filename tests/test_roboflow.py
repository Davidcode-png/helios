from __future__ import annotations

import base64
import io
import json
import os

import httpx
import pytest
from PIL import Image

from helios import config
from helios.roboflow import RoboflowClient, RoboflowError


def _ok_body(text: str = "yes", **overrides):
    body = {
        "inference_id": "inf-1",
        "time": 0.25,
        "resolved_model": {"model_id": "qwen-pretrains/2"},
        "image": {"width": 448, "height": 256},
        "response": text,
    }
    body.update(overrides)
    return body


def _client(handler, **kwargs) -> RoboflowClient:
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("sleep", lambda _: None)
    return RoboflowClient(transport=httpx.MockTransport(handler), **kwargs)


def _decode_png(payload: dict) -> Image.Image:
    raw = base64.b64decode(payload["image"]["value"])
    return Image.open(io.BytesIO(raw))


def test_lmm_posts_single_base64_image_and_parses_response():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=_ok_body("Frame 4"),
            headers={"x-processing-time": "0.4", "x-model-id": "qwen3vl-2b-instruct"},
        )

    image = Image.new("RGB", (448, 256), (10, 20, 30))
    with _client(handler) as client:
        response = client.lmm(image, "Which frame?", max_new_tokens=32)

    assert seen["url"] == "https://serverless.roboflow.com/infer/lmm"
    assert seen["auth"] == "Bearer test-key"
    assert "test-key" not in seen["url"]
    body = seen["body"]
    assert body["model_id"] == config.ROBOFLOW_VLM_MODEL == "qwen3vl-2b-instruct"
    assert body["prompt"] == "Which frame?"
    assert body["max_new_tokens"] == 32
    assert body["image"]["type"] == "base64"
    decoded = _decode_png(body)
    assert decoded.size == (448, 256)
    assert decoded.convert("RGB").getpixel((0, 0)) == (10, 20, 30)

    assert response.text == "Frame 4"
    assert response.model_id == "qwen3vl-2b-instruct"
    assert response.inference_id == "inf-1"
    assert response.provider_time_s == 0.25
    assert response.processing_time_s == 0.4
    assert response.execution_seconds == 0.4
    assert response.image_size == (448, 256)
    assert response.attempts == 1
    assert response.wall_s >= 0.0


def test_execution_seconds_falls_back_to_body_time_and_default_model_name():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_body("ok"))

    with _client(handler) as client:
        response = client.lmm(None, "hello")
    assert response.processing_time_s is None
    assert response.provider_time_s == 0.25
    assert response.execution_seconds == 0.25
    assert response.model_id == config.ROBOFLOW_VLM_MODEL


def test_text_only_call_sends_blank_image_and_model_override():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_ok_body("42"), headers={"x-model-id": "other-model"})

    with _client(handler) as client:
        response = client.lmm(None, "What is 17 + 25?", model_id="other-model", max_new_tokens=8)
    decoded = _decode_png(seen["body"])
    assert decoded.size == (64, 64)
    assert decoded.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
    assert seen["body"]["model_id"] == "other-model"
    assert response.model_id == "other-model"
    assert response.text == "42"


def test_retries_retryable_statuses_and_transport_errors():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503, json={"message": "busy"})
        if len(calls) == 2:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(200, json=_ok_body("ok"))

    with _client(handler, max_attempts=3, backoff_s=0.5, sleep=sleeps.append) as client:
        response = client.lmm(None, "hi")
    assert response.text == "ok"
    assert response.attempts == 3
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]


def test_retry_exhaustion_raises_after_last_attempt():
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, json={"message": "Internal error."})

    with _client(handler, max_attempts=3, backoff_s=0.25, sleep=sleeps.append) as client:
        with pytest.raises(RoboflowError) as info:
            client.lmm(None, "hi")
    assert info.value.status_code == 500
    assert info.value.message == "Internal error."
    assert len(calls) == 3
    assert sleeps == [0.25, 0.5]


def test_client_errors_are_not_retried_and_api_key_is_redacted():
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, json={"message": "Could not load image for key test-key"})

    with _client(handler) as client:
        with pytest.raises(RoboflowError) as info:
            client.lmm(None, "hi")
    assert info.value.status_code == 400
    assert "test-key" not in str(info.value)
    assert "***" in info.value.message
    assert len(calls) == 1


def test_non_json_and_missing_response_field_are_reported():
    def not_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    def no_response(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"inference_id": "x"})

    with _client(not_json) as client:
        with pytest.raises(RoboflowError, match="not JSON"):
            client.lmm(None, "hi")
    with _client(no_response) as client:
        with pytest.raises(RoboflowError, match="no string 'response' field") as info:
            client.lmm(None, "hi")
    assert info.value.status_code == 200


def test_missing_api_key_raises_before_any_request(monkeypatch, tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request should be sent without an API key")

    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    with _client(handler, api_key="") as client:
        with pytest.raises(RoboflowError, match="ROBOFLOW_API_KEY is not set") as info:
            client.lmm(None, "hi")
    assert info.value.status_code is None


def test_api_key_loads_from_env_file_and_existing_env_wins(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nROBOFLOW_API_KEY="from-dotenv"\nOTHER=value=with=equals\n', encoding="utf-8"
    )
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    monkeypatch.delenv("OTHER", raising=False)

    config.load_env(env_file)
    assert os.environ["ROBOFLOW_API_KEY"] == "from-dotenv"
    assert os.environ["OTHER"] == "value=with=equals"

    monkeypatch.setenv("ROBOFLOW_API_KEY", "from-env")
    config.load_env(env_file)
    assert os.environ["ROBOFLOW_API_KEY"] == "from-env"


def test_env_file_key_is_used_when_no_key_argument(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("ROBOFLOW_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_FILE", env_file)
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=_ok_body("ok"))

    try:
        with RoboflowClient(transport=httpx.MockTransport(handler), sleep=lambda _: None) as client:
            client.lmm(None, "hi")
    finally:
        os.environ.pop("ROBOFLOW_API_KEY", None)
    assert seen["auth"] == "Bearer file-key"


def test_invalid_arguments_are_rejected_before_any_request():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(ValueError, match="max_attempts"):
        RoboflowClient(api_key="k", max_attempts=0)
    with _client(handler) as client:
        with pytest.raises(ValueError, match="prompt"):
            client.lmm(None, "   ")
        with pytest.raises(ValueError, match="max_new_tokens"):
            client.lmm(None, "hi", max_new_tokens=0)
