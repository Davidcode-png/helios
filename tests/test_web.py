"""End-to-end API tests for the Helios FastAPI app with faked Roboflow/Gemini work."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import av
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from helios import investigate
from helios.agent import AgentController
from helios.bench import write_json_atomic
from helios.cost import CostEntry, CostLedger, utc_now_iso
from helios.video import VideoError
from src.core.config import settings
from src.core.storage import RunPaths
from src.domain.models.auth import anon_owner_key
from src.main import create_app

TEST_ROBOFLOW_KEY = "test-roboflow-key"
TEST_GEMINI_KEY = "test-gemini-key"
TEST_VISITOR_ID = "test-visitor-0001"
TEST_OWNER_KEY = anon_owner_key(TEST_VISITOR_ID, "testclient")


def _client(app: Any) -> TestClient:
    """Test client that always identifies as one stable anonymous visitor."""
    return TestClient(app, headers={"X-Helios-Visitor": TEST_VISITOR_ID})


def _encode_clip(path: Path, *, seconds: float = 1.0, fps: int = 10) -> Path:
    """Encode a tiny deterministic mpeg4 clip with PyAV (no ffmpeg binary needed)."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height = 160, 90
        stream.pix_fmt = "yuv420p"
        for index in range(round(seconds * fps)):
            image = Image.new("RGB", (160, 90), ((index * 25) % 256, 60, 120))
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


class RunRecorder:
    """Fake ``investigate.run_investigation`` that records its arguments."""

    def __init__(
        self,
        *,
        answer: str = "pink",
        error: dict[str, Any] | None = None,
        raise_exc: Exception | None = None,
        gate: threading.Event | None = None,
        started: threading.Event | None = None,
    ):
        self.answer = answer
        self.error = error
        self.raise_exc = raise_exc
        self.gate = gate
        self.started = started
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def __call__(
        self,
        frames,
        *,
        question: str,
        strategy,
        client,
        timestamps_s=None,
        ledger=None,
        run_id: str = "",
        model_id: str | None = None,
        max_new_tokens: int = 512,
        case_id: str = "video",
    ) -> dict[str, Any]:
        if self.gate is not None and self.started is not None:
            self.started.set()
            assert self.gate.wait(timeout=10), "test gate was never released"
        call = {
            "n_frames": len(frames),
            "frame_size": frames[0].size if frames else None,
            "question": question,
            "strategy": strategy.name,
            "strategy_obj": strategy,
            "client_model": client.model_id,
            "timestamps_s": None if timestamps_s is None else list(timestamps_s),
            "run_id": run_id,
            "model_id": model_id,
            "max_new_tokens": max_new_tokens,
            "case_id": case_id,
            "has_ledger": ledger is not None,
        }
        with self._lock:
            self.calls.append(call)
        if self.raise_exc is not None:
            raise self.raise_exc
        answer = "" if self.error else self.answer
        describe = getattr(strategy, "describe", None)
        last_trace = getattr(strategy, "last_trace", None)
        return {
            "schema_version": 1,
            "kind": "video_investigation",
            "run_id": run_id,
            "strategy": strategy.name,
            "model_id": model_id or client.model_id,
            "case_id": case_id,
            "question": question.strip(),
            "answer": answer,
            "raw_answer": answer,
            "error": self.error,
            "wall_s": 0.123,
            "n_calls": 1,
            "credits": 0.0001,
            "usd": 0.0004,
            "usd_roboflow": 0.0004,
            "usd_controller": 0.0,
            "cost": {"basis": "estimate", "credits": 0.0001, "usd": 0.0004},
            "strategy_config": describe() if callable(describe) else {},
            "controller": last_trace() if callable(last_trace) else None,
            "observations": [
                {
                    "tool": "look",
                    "frame_indices": [0],
                    "prompt": "What colour is it?",
                    "answer": "pink",
                    "model_id": "qwen3vl-2b-instruct",
                    "inference_id": "inf-1",
                    "wall_s": 0.2,
                    "execution_seconds": 0.05,
                    "seconds_basis": "provider",
                    "provider_reported_timing": True,
                    "credits": 0.0001,
                    "usd": 0.0004,
                    "attempts": 1,
                }
            ],
            "timestamps_s": None
            if timestamps_s is None
            else [round(float(value), 4) for value in timestamps_s],
            "started_utc": utc_now_iso(),
        }


OVERRIDE_FIELDS: dict[str, str] = {
    "data_dir": "HELIOS_WEB_DATA_DIR",
    "samples_dir": "HELIOS_SAMPLES_DIR",
    "ledger_path": "HELIOS_LEDGER",
    "vlm_model": "HELIOS_ROBOFLOW_MODEL",
    "controller_model": "HELIOS_GEMINI_MODEL",
    "max_upload_mb": "HELIOS_WEB_MAX_UPLOAD_MB",
    "max_video_seconds": "HELIOS_WEB_MAX_VIDEO_SECONDS",
    "max_frames": "HELIOS_WEB_MAX_FRAMES",
    "max_question_chars": "HELIOS_WEB_MAX_QUESTION_CHARS",
    "max_steps": "HELIOS_WEB_MAX_STEPS",
    "runs_per_hour": "HELIOS_WEB_RUNS_PER_HOUR",
    "max_concurrent": "HELIOS_WEB_MAX_CONCURRENT",
    "max_side": "HELIOS_WEB_MAX_SIDE",
    "stale_after_s": "HELIOS_WEB_STALE_AFTER_S",
}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Temporary samples, data dir and ledger plus deterministic fake provider keys."""
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    clip_path = _encode_clip(samples_dir / "tiny.mp4")
    Image.new("RGB", (160, 90), (75, 136, 162)).save(samples_dir / "tiny.jpg", "JPEG")
    manifest = [
        {
            "id": "tiny",
            "title": "Tiny clip",
            "description": "A one-second synthetic test clip.",
            "filename": "tiny.mp4",
            "poster": "tiny.jpg",
            "duration_s": 1.0,
            "width": 160,
            "height": 90,
            "suggested_question": "What colour is the clip? Answer with one word.",
            "suggested_frames": 4,
            "source": "test fixture",
        }
    ]
    (samples_dir / "index.json").write_text(json.dumps(manifest), encoding="utf-8")
    clip_bytes = clip_path.read_bytes()

    defaults: dict[str, Any] = {
        "ROBOFLOW_API_KEY": TEST_ROBOFLOW_KEY,
        "GEMINI_API_KEY": TEST_GEMINI_KEY,
        "HELIOS_ROBOFLOW_MODEL": "",
        "HELIOS_GEMINI_MODEL": "",
        "BREVO_API_KEY": "",
        "BREVO_SENDER_EMAIL": "",
        "BREVO_SENDER_NAME": "Helios",
        "DATABASE_URL": "",
        "BACKEND_CORS_ORIGINS": "*",
        "HELIOS_FRONTEND_URL": "http://localhost:5173",
        "HELIOS_AUTH_TRIAL_RUNS": 3,
        "HELIOS_AUTH_MAGIC_LINK_TTL_MINUTES": 15,
        "HELIOS_AUTH_SESSION_TTL_DAYS": 30,
        "HELIOS_AUTH_MAGIC_LINKS_PER_15MIN": 5,
        "HELIOS_WEB_DATA_DIR": str(tmp_path / "web"),
        "HELIOS_SAMPLES_DIR": str(samples_dir),
        "HELIOS_LEDGER": str(tmp_path / "ledger.jsonl"),
        "HELIOS_WEB_MAX_UPLOAD_MB": 40.0,
        "HELIOS_WEB_MAX_VIDEO_SECONDS": 90.0,
        "HELIOS_WEB_MAX_FRAMES": 16,
        "HELIOS_WEB_MAX_QUESTION_CHARS": 500,
        "HELIOS_WEB_MAX_STEPS": 10,
        "HELIOS_WEB_RUNS_PER_HOUR": 20,
        "HELIOS_WEB_MAX_CONCURRENT": 2,
        "HELIOS_WEB_MAX_SIDE": 768,
        "HELIOS_WEB_STALE_AFTER_S": 900.0,
        "HELIOS_WEB_MAX_NEW_TOKENS": 512,
        "HELIOS_WEB_CONTROLLER_MAX_OUTPUT_TOKENS": 1024,
        "app_name": "Helios API",
        "app_version": "0.1.0",
        "debug": False,
    }

    def build(**overrides: Any) -> tuple[Any, Any]:
        applied = dict(defaults)
        for name, value in overrides.items():
            field = OVERRIDE_FIELDS.get(name, name)
            if field in ("HELIOS_ROBOFLOW_MODEL", "HELIOS_GEMINI_MODEL") and value is None:
                value = ""
            applied[field] = value
        for name, value in applied.items():
            monkeypatch.setattr(settings, name, value)
        return create_app(), settings

    return {
        "build": build,
        "clip_bytes": clip_bytes,
        "manifest": manifest,
        "samples_dir": samples_dir,
        "tmp_path": tmp_path,
    }


def _wait_for(client: TestClient, run_id: str, *, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/investigations/{run_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in ("done", "failed"):
            return last
        time.sleep(0.02)
    raise AssertionError(f"investigation {run_id} did not finish; last={last}")


def _upload(
    client: TestClient,
    content: bytes,
    *,
    filename: str = "clip.mp4",
    content_type: str = "video/mp4",
    **fields: Any,
):
    data: dict[str, str] = {
        "question": "What colour is the clip?",
        "strategy": "one_shot",
        "frames": "4",
    }
    for key, value in fields.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = str(value)
    return client.post(
        "/api/v1/investigations",
        data=data,
        files={"video": (filename, content, content_type)},
    )


def _run_sample(client: TestClient, *, headers: dict[str, str] | None = None, **body: Any):
    payload = {"sample_id": "tiny", "strategy": "one_shot"}
    payload.update(body)
    return client.post("/api/v1/investigations/samples", json=payload, headers=headers)


# --------------------------------------------------------------------------- system


def test_health_reports_keys_budget_limits_and_never_key_values(workspace):
    app, settings = workspace["build"]()
    ledger_path = settings.ledger_path
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    entry = CostEntry(
        ts=utc_now_iso(),
        run_id="previous-run",
        kind="vlm_call",
        label="look",
        usd=0.5,
        wall_seconds=0.2,
        model="qwen3vl-2b-instruct",
        meta={"provider": "roboflow_serverless", "credits": 0.25},
    )
    CostLedger(ledger_path).log(entry)

    client = _client(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "helios"
    assert body["live_ready"] is True
    assert body["keys"] == {"roboflow": True, "gemini": True}
    assert body["budget"] == {
        "spent_usd": 0.5,
        "budget_usd": 13.0,
        "remaining_usd": 12.5,
        "roboflow_credits_used": 0.25,
        "roboflow_free_credits_per_month": 10.0,
        "ledger_ok": True,
    }
    assert body["limits"] == {
        "max_upload_mb": 40.0,
        "max_video_seconds": 90.0,
        "max_frames": 16,
        "max_question_chars": 500,
        "max_steps": 10,
        "runs_per_hour": 20,
        "max_concurrent": 2,
        "trial_runs": 3,
    }
    assert body["auth"] == {"magic_link_ready": False, "trial_runs": 3}
    assert TEST_ROBOFLOW_KEY not in response.text
    assert TEST_GEMINI_KEY not in response.text


def test_health_reports_missing_keys_and_corrupt_ledger(workspace, monkeypatch):
    app, settings = workspace["build"]()
    monkeypatch.setattr(settings, "ROBOFLOW_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    settings.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    settings.ledger_path.write_text("not json\n", encoding="utf-8")

    body = _client(app).get("/api/v1/health").json()
    assert body["live_ready"] is False
    assert body["keys"] == {"roboflow": False, "gemini": False}
    assert body["budget"]["spent_usd"] == 0.0
    assert body["budget"]["ledger_ok"] is False


def test_root_and_openapi(workspace):
    app, _ = workspace["build"]()
    client = _client(app)
    assert client.get("/api/v1").json() == {
        "service": "helios",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert "/api/v1/health" in paths
    assert "/api/v1/investigations" in paths
    assert "/api/v1/investigations/samples" in paths
    assert "/api/v1/investigations/{run_id}/frames/{index}" in paths


# -------------------------------------------------------------------------- samples


def test_samples_list_and_serve_manifest_assets(workspace):
    app, _ = workspace["build"]()
    client = _client(app)

    response = client.get("/api/v1/samples")
    assert response.status_code == 200
    samples = response.json()
    assert len(samples) == 1
    sample = samples[0]
    assert sample["id"] == "tiny"
    assert sample["suggested_question"] == workspace["manifest"][0]["suggested_question"]
    assert sample["poster_url"] == "/api/v1/samples/tiny/poster"
    assert sample["video_url"] == "/api/v1/samples/tiny/video"

    poster = client.get(sample["poster_url"])
    assert poster.status_code == 200
    assert poster.headers["content-type"] == "image/jpeg"
    assert poster.content == (workspace["samples_dir"] / "tiny.jpg").read_bytes()

    video = client.get(sample["video_url"])
    assert video.status_code == 200
    assert video.headers["content-type"] == "video/mp4"
    assert video.content == workspace["clip_bytes"]

    partial = client.get(sample["video_url"], headers={"Range": "bytes=0-9"})
    assert partial.status_code == 206
    assert partial.content == workspace["clip_bytes"][:10]
    assert partial.headers["content-range"].startswith("bytes 0-9/")


def test_sample_assets_and_ids_return_404(workspace):
    app, settings = workspace["build"]()
    client = _client(app)
    assert client.get("/api/v1/samples/missing/poster").status_code == 404
    assert client.get("/api/v1/samples/missing/video").status_code == 404
    assert client.get("/api/v1/samples/Not%20Valid/poster").status_code == 404

    # A manifest entry whose file escapes the samples directory must not be served.
    manifest = [
        dict(
            workspace["manifest"][0],
            id="escape",
            filename="../outside.mp4",
            poster="../outside.jpg",
        )
    ]
    (settings.samples_dir / "index.json").write_text(json.dumps(manifest), encoding="utf-8")
    (settings.data_dir.parent / "outside.mp4").write_bytes(b"secret")
    assert client.get("/api/v1/samples/escape/video").status_code == 404
    assert client.get("/api/v1/samples/escape/poster").status_code == 404


# --------------------------------------------------------------------------- uploads


def test_upload_queues_investigation_and_serves_frames_video_and_detail(workspace, monkeypatch):
    recorder = RunRecorder()
    monkeypatch.setattr(investigate, "run_investigation", recorder)
    app, settings = workspace["build"]()
    client = _client(app)

    response = _upload(
        client,
        workspace["clip_bytes"],
        filename="../../holiday.mp4",
        frames=4,
        max_steps=3,
        start_s=0,
        end_s=1,
        thinking_level="",
    )
    assert response.status_code == 202, response.text
    created = response.json()
    run_id = created["id"]
    assert created["run_id"] == run_id
    assert created["status"] == "queued"
    assert created["status_url"] == f"/api/v1/investigations/{run_id}"
    assert run_id.startswith("web-one_shot-")

    detail = _wait_for(client, run_id)
    assert detail["id"] == run_id
    assert detail["status"] == "done"
    assert detail["stage"] == "done"
    assert detail["question"] == "What colour is the clip?"
    assert detail["strategy"] == "one_shot"
    assert detail["answer"] == "pink"
    assert detail["error"] is None
    assert detail["usd"] == pytest.approx(0.0004)
    assert detail["n_calls"] == 1
    assert detail["observations"][0]["answer"] == "pink"
    assert detail["started_utc"] and detail["finished_utc"]
    assert detail["config"] == {
        "frames": 4,
        "start_s": 0.0,
        "end_s": 1.0,
        "max_steps": 3,
        "thinking_level": None,
        "max_new_tokens": 512,
        "max_side": 768,
        "vlm_model": "qwen3vl-2b-instruct",
        "controller_model": None,
    }

    video = detail["video"]
    assert video["filename"] == "holiday.mp4"
    assert video["source"] == "upload"
    assert video["sample_id"] is None
    assert video["duration_s"] == pytest.approx(1.0, abs=0.05)
    assert video["width"] == 160 and video["height"] == 90
    assert video["fps"] == pytest.approx(10.0)
    assert video["codec"] == "mpeg4"
    assert video["n_frames_sampled"] == 4
    assert video["frame_width"] == 160 and video["frame_height"] == 90
    assert video["size_bytes"] == len(workspace["clip_bytes"])
    assert video["browser_playable"] is True
    assert detail["video_url"] == f"/api/v1/investigations/{run_id}/video"

    sampling = detail["sampling"]
    assert sampling["n_frames"] == 4
    assert sampling["start_s"] == 0.0
    assert sampling["end_s"] == pytest.approx(1.0, abs=0.05)
    assert len(sampling["timestamps_s"]) == 4
    assert "video_path" not in sampling

    frames = detail["frames"]
    assert [frame["index"] for frame in frames] == [0, 1, 2, 3]
    assert [frame["image_url"] for frame in frames] == [
        f"/api/v1/investigations/{run_id}/frames/{index}" for index in range(4)
    ]
    assert frames[0]["label"].startswith("Frame 0 · 00:")
    assert frames[1]["timestamp_s"] == sampling["timestamps_s"][1]

    frame_response = client.get(frames[2]["image_url"])
    assert frame_response.status_code == 200
    assert frame_response.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(frame_response.content)).size == (160, 90)

    video_response = client.get(detail["video_url"])
    assert video_response.status_code == 200
    assert video_response.headers["content-type"] == "video/mp4"
    assert video_response.content == workspace["clip_bytes"]

    assert client.get(f"/api/v1/investigations/{run_id}/frames/4").status_code == 404
    assert client.get(f"/api/v1/investigations/{run_id}/frames/-1").status_code == 404

    assert len(recorder.calls) == 1
    call = recorder.calls[0]
    assert call["n_frames"] == 4
    assert call["question"] == "What colour is the clip?"
    assert call["strategy"] == "one_shot"
    assert call["run_id"] == run_id
    assert call["case_id"] == "video_holiday"
    assert call["timestamps_s"] == sampling["timestamps_s"]
    assert call["has_ledger"] is True
    assert call["frame_size"] == (160, 90)
    assert call["max_new_tokens"] == 512

    stored = (settings.data_dir / "runs" / run_id).resolve()
    assert stored.is_dir()
    for path in stored.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".txt"):
            text = path.read_text(encoding="utf-8")
            assert TEST_ROBOFLOW_KEY not in text
            assert TEST_GEMINI_KEY not in text


def test_upload_agent_strategy_wiring_uses_controller_settings(workspace, monkeypatch):
    recorder = RunRecorder()
    monkeypatch.setattr(investigate, "run_investigation", recorder)
    app, _ = workspace["build"](vlm_model="qwen3vl-7b-instruct", controller_model="gemini-custom")
    client = _client(app)

    response = _upload(
        client,
        workspace["clip_bytes"],
        strategy="agent",
        frames="2",
        max_steps="5",
        thinking_level="high",
    )
    assert response.status_code == 202, response.text
    detail = _wait_for(client, response.json()["id"])
    assert detail["status"] == "done"
    assert detail["strategy"] == "agent"
    assert detail["strategy_config"] == {
        "controller_model": "gemini-custom",
        "max_steps": 5,
        "thinking_level": "high",
        "max_controller_output_tokens": 1024,
    }
    # The fake runner never executes the controller, so no trace was recorded yet.
    assert detail["controller"] is None
    assert detail["config"]["controller_model"] == "gemini-custom"
    assert detail["config"]["vlm_model"] == "qwen3vl-7b-instruct"

    call = recorder.calls[0]
    agent = call["strategy_obj"]
    assert isinstance(agent, AgentController)
    assert agent.max_steps == 5
    assert agent.thinking_level == "high"
    assert agent.model == "gemini-custom"
    assert call["client_model"] == "qwen3vl-7b-instruct"
    assert call["model_id"] == "qwen3vl-7b-instruct"


def test_upload_validation_errors_do_not_leave_run_directories(workspace, monkeypatch):
    monkeypatch.setattr(investigate, "run_investigation", RunRecorder())
    clip = workspace["clip_bytes"]
    app, _ = workspace["build"](max_upload_mb=0.02, max_video_seconds=5.0)
    client = _client(app)
    service = app.state.service

    bad_ext = _upload(client, b"hello", filename="notes.txt", content_type="text/plain")
    assert bad_ext.status_code == 415
    assert "unsupported video file type .txt" in bad_ext.json()["detail"]

    # An empty filename is sent without a filename parameter, so FastAPI rejects it as malformed.
    no_name = _upload(client, clip, filename="", content_type="application/octet-stream")
    assert no_name.status_code == 422

    empty = _upload(client, b"")
    assert empty.status_code == 422
    assert "empty" in empty.json()["detail"]

    garbage = _upload(client, b"this is not a video" * 20)
    assert garbage.status_code == 422
    assert "could not read a video stream" in garbage.json()["detail"]

    too_large = _upload(client, b"x" * 30_000)
    assert too_large.status_code == 413
    assert "0.02 MB upload limit" in too_large.json()["detail"]

    blank_question = _upload(client, clip, question="   ")
    assert blank_question.status_code == 422
    assert "question must not be empty" in blank_question.json()["detail"]

    long_question = _upload(client, clip, question="q" * 501)
    assert long_question.status_code == 422
    assert "at most 500 characters" in long_question.json()["detail"]

    bad_strategy = _upload(client, clip, strategy="magic")
    assert bad_strategy.status_code == 422
    assert "strategy" in bad_strategy.json()["detail"]

    bad_level = _upload(client, clip, thinking_level="extreme")
    assert bad_level.status_code == 422
    assert "thinking_level" in bad_level.json()["detail"]

    for fields, needle in (
        ({"frames": "0"}, "frames must be between 1 and 16"),
        ({"frames": "17"}, "frames must be between 1 and 16"),
        ({"frames": "abc"}, "frames must be an integer"),
        ({"max_steps": "0"}, "max_steps must be between 1 and 10"),
        ({"max_steps": "11"}, "max_steps must be between 1 and 10"),
        ({"start_s": "abc"}, "start_s must be a number"),
        ({"start_s": "1", "end_s": "1"}, "end_s must be greater than start_s"),
        ({"start_s": "-1"}, "start_s must be >= 0"),
        ({"end_s": "0"}, "end_s must be > 0"),
    ):
        response = _upload(client, clip, **fields)
        assert response.status_code == 422, (fields, response.text)
        assert needle in response.json()["detail"], (fields, response.text)

    missing_video = client.post(
        "/api/v1/investigations", data={"question": "What colour?", "strategy": "one_shot"}
    )
    assert missing_video.status_code == 422

    assert service.store.list_run_ids() == []
    assert list(service.store.runs_dir.iterdir()) == []

    # The slot is still free after rejected uploads, so a valid upload still runs.
    ok = _upload(client, clip)
    assert ok.status_code == 202, ok.text
    assert _wait_for(client, ok.json()["id"])["status"] == "done"


def test_upload_rejects_video_longer_than_limit(workspace, monkeypatch):
    monkeypatch.setattr(investigate, "run_investigation", RunRecorder())
    app, _ = workspace["build"](max_video_seconds=0.5)
    client = _client(app)
    response = _upload(client, workspace["clip_bytes"])
    assert response.status_code == 422
    assert "the limit is 0.5 s" in response.json()["detail"]
    assert app.state.service.store.list_run_ids() == []


# --------------------------------------------------------------------------- samples runs


def test_sample_run_defaults_to_suggested_question_and_frames(workspace, monkeypatch):
    recorder = RunRecorder()
    monkeypatch.setattr(investigate, "run_investigation", recorder)
    app, _ = workspace["build"]()
    client = _client(app)

    response = _run_sample(client)
    assert response.status_code == 202, response.text
    run_id = response.json()["id"]
    detail = _wait_for(client, run_id)
    assert detail["status"] == "done"
    assert detail["question"] == "What colour is the clip? Answer with one word."
    assert detail["config"]["frames"] == 4
    assert detail["video"]["source"] == "sample"
    assert detail["video"]["sample_id"] == "tiny"
    assert detail["video"]["filename"] == "tiny.mp4"
    assert detail["video"]["browser_playable"] is True
    assert detail["video"]["n_frames_sampled"] == 4
    assert len(detail["frames"]) == 4
    assert recorder.calls[0]["question"] == "What colour is the clip? Answer with one word."
    assert recorder.calls[0]["n_frames"] == 4

    assert client.get(detail["video_url"]).content == workspace["clip_bytes"]
    assert client.get(detail["frames"][0]["image_url"]).status_code == 200


def test_sample_run_accepts_overrides_and_rejects_bad_requests(workspace, monkeypatch):
    recorder = RunRecorder()
    monkeypatch.setattr(investigate, "run_investigation", recorder)
    app, _ = workspace["build"]()
    client = _client(app)

    response = _run_sample(
        client,
        question="Custom question?",
        strategy="agent",
        frames=2,
        max_steps=2,
        start_s=0.0,
        end_s=0.5,
        thinking_level="low",
    )
    assert response.status_code == 202, response.text
    detail = _wait_for(client, response.json()["id"])
    assert detail["status"] == "done"
    assert detail["question"] == "Custom question?"
    assert detail["strategy"] == "agent"
    assert detail["config"]["max_steps"] == 2
    assert detail["config"]["thinking_level"] == "low"
    assert detail["config"]["start_s"] == 0.0
    assert detail["config"]["end_s"] == 0.5
    assert detail["sampling"]["n_frames"] == 2
    assert detail["sampling"]["end_s"] == pytest.approx(0.5)
    call = recorder.calls[0]
    assert call["question"] == "Custom question?"
    assert call["n_frames"] == 2
    assert call["strategy_obj"].max_steps == 2
    assert call["strategy_obj"].thinking_level == "low"

    assert _run_sample(client, sample_id="missing").status_code == 404
    assert _run_sample(client, sample_id="Bad Id!").status_code == 404
    assert _run_sample(client, unknown_field=1).status_code == 422
    assert _run_sample(client, frames=0).status_code == 422
    assert _run_sample(client, frames=17).status_code == 422
    assert _run_sample(client, start_s=0.5, end_s=0.5).status_code == 422
    assert _run_sample(client, strategy="nope").status_code == 422
    assert _run_sample(client, thinking_level="max").status_code == 422


def test_sample_run_out_of_range_window_fails_job_with_video_error(workspace, monkeypatch):
    monkeypatch.setattr(investigate, "run_investigation", RunRecorder())
    app, _ = workspace["build"]()
    client = _client(app)
    response = _run_sample(client, start_s=5.0, end_s=6.0)
    assert response.status_code == 202, response.text
    detail = _wait_for(client, response.json()["id"])
    assert detail["status"] == "failed"
    assert detail["stage"] == "failed"
    assert detail["answer"] is None
    assert detail["error"]["type"] == "VideoError"
    assert "past the end of the video" in detail["error"]["message"]
    assert detail["frames"] == []
    assert detail["video"]["duration_s"] == pytest.approx(1.0, abs=0.05)
    assert detail["video_url"] is not None
    assert client.get(f"/api/v1/investigations/{detail['id']}/frames/0").status_code == 404


# --------------------------------------------------------------------------- failures


def test_provider_error_in_result_marks_investigation_failed(workspace, monkeypatch):
    error = {"type": "RoboflowError", "status_code": 429, "message": "credits exhausted"}
    monkeypatch.setattr(investigate, "run_investigation", RunRecorder(error=error))
    app, _ = workspace["build"]()
    client = _client(app)
    response = _run_sample(client)
    assert response.status_code == 202
    detail = _wait_for(client, response.json()["id"])
    assert detail["status"] == "failed"
    assert detail["error"] == error
    assert detail["answer"] is None
    # Evidence gathered before the provider failure is kept for the trace panel.
    assert len(detail["observations"]) == 1
    assert detail["frames"]  # frames were sampled before the failed provider call
    summary = client.get("/api/v1/investigations").json()[0]
    assert summary["status"] == "failed"
    assert summary["error_message"] == "credits exhausted"
    assert summary["answer"] is None


def test_unexpected_worker_exception_marks_investigation_failed(workspace, monkeypatch):
    monkeypatch.setattr(
        investigate, "run_investigation", RunRecorder(raise_exc=RuntimeError("boom"))
    )
    app, _ = workspace["build"]()
    client = _client(app)
    response = _run_sample(client)
    assert response.status_code == 202
    detail = _wait_for(client, response.json()["id"])
    assert detail["status"] == "failed"
    assert detail["error"] == {"type": "RuntimeError", "status_code": None, "message": "boom"}
    assert detail["frames"]


def test_extract_frames_error_marks_failed_before_sampling(workspace, monkeypatch):
    from src.domain.services import investigations as investigations_service

    def broken_extract(*args, **kwargs):
        raise VideoError("cannot decode")

    monkeypatch.setattr(investigations_service, "extract_frames", broken_extract)
    app, _ = workspace["build"]()
    client = _client(app)
    response = _run_sample(client)
    assert response.status_code == 202
    detail = _wait_for(client, response.json()["id"])
    assert detail["status"] == "failed"
    assert detail["error"] == {
        "type": "VideoError",
        "status_code": None,
        "message": "cannot decode",
    }
    assert detail["frames"] == []
    assert detail["video"]["filename"] == "tiny.mp4"


# --------------------------------------------------------------------------- guards


def test_missing_keys_return_503_and_do_not_create_runs(workspace, monkeypatch):
    monkeypatch.setattr(investigate, "run_investigation", RunRecorder())
    app, _ = workspace["build"]()
    monkeypatch.setattr(settings, "ROBOFLOW_API_KEY", "")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", TEST_GEMINI_KEY)
    client = _client(app)

    for payload in (
        {"sample_id": "tiny", "strategy": "agent"},
        {"sample_id": "tiny", "strategy": "one_shot"},
    ):
        response = client.post("/api/v1/investigations/samples", json=payload)
        assert response.status_code == 503
        assert "ROBOFLOW_API_KEY" in response.json()["detail"]
        assert "GEMINI_API_KEY" not in response.json()["detail"]

    monkeypatch.setattr(settings, "ROBOFLOW_API_KEY", TEST_ROBOFLOW_KEY)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    agent_response = _run_sample(client, strategy="agent")
    assert agent_response.status_code == 503
    assert "GEMINI_API_KEY" in agent_response.json()["detail"]

    one_shot = _run_sample(client, strategy="one_shot")
    assert one_shot.status_code == 202, one_shot.text
    assert _wait_for(client, one_shot.json()["id"])["status"] == "done"

    upload_response = _upload(client, workspace["clip_bytes"], strategy="agent")
    assert upload_response.status_code == 503
    assert "GEMINI_API_KEY" in upload_response.json()["detail"]
    assert len(app.state.service.store.list_run_ids()) == 1


def test_rate_limit_per_client_returns_429_and_honours_forwarded_for(workspace, monkeypatch):
    monkeypatch.setattr(investigate, "run_investigation", RunRecorder())
    app, _ = workspace["build"](runs_per_hour=2, max_concurrent=4)
    client = _client(app)

    first = _run_sample(client)
    second = _run_sample(client)
    assert first.status_code == 202 and second.status_code == 202
    third = _run_sample(client)
    assert third.status_code == 429
    assert third.headers["retry-after"] == "60"
    assert "rate limit reached" in third.json()["detail"]
    assert "2 investigations per hour" in third.json()["detail"]

    other = _run_sample(client, headers={"X-Forwarded-For": "203.0.113.7, 10.0.0.1"})
    assert other.status_code == 202, other.text

    for created in (first, second, other):
        assert _wait_for(client, created.json()["id"])["status"] == "done"


def test_busy_returns_503_when_worker_slots_are_full(workspace, monkeypatch):
    gate = threading.Event()
    started = threading.Event()
    recorder = RunRecorder(gate=gate, started=started)
    monkeypatch.setattr(investigate, "run_investigation", recorder)
    app, _ = workspace["build"](max_concurrent=1)
    client = _client(app)
    try:
        first = _run_sample(client)
        assert first.status_code == 202
        assert started.wait(timeout=5), "worker never started"
        second = _run_sample(client, headers={"X-Forwarded-For": "203.0.113.9"})
        assert second.status_code == 503
        assert second.headers["retry-after"] == "5"
        assert "busy" in second.json()["detail"]
    finally:
        gate.set()

    first_detail = _wait_for(client, first.json()["id"])
    assert first_detail["status"] == "done"
    time.sleep(0.05)  # let the worker's finally-block release the slot
    third = _run_sample(client)
    assert third.status_code == 202, third.text
    assert _wait_for(client, third.json()["id"])["status"] == "done"


# --------------------------------------------------------------------------- history / read


def test_list_investigations_is_newest_first_and_respects_limit(workspace, monkeypatch):
    recorder = RunRecorder()
    monkeypatch.setattr(investigate, "run_investigation", recorder)
    app, _ = workspace["build"](runs_per_hour=10, max_concurrent=4)
    client = _client(app)

    created = []
    for question in ("First?", "Second?", "Third?"):
        response = _run_sample(client, question=question)
        assert response.status_code == 202
        run_id = response.json()["id"]
        _wait_for(client, run_id)
        created.append((run_id, question))
        time.sleep(0.01)

    listing = client.get("/api/v1/investigations").json()
    assert [item["question"] for item in listing] == ["Third?", "Second?", "First?"]
    assert [item["id"] for item in listing] == [run_id for run_id, _ in reversed(created)]
    assert listing[0]["status"] == "done"
    assert listing[0]["video_filename"] == "tiny.mp4"
    assert listing[0]["duration_s"] == pytest.approx(1.0, abs=0.05)
    assert listing[0]["n_frames"] == 4
    assert listing[0]["answer"] == "pink"
    assert listing[0]["usd"] == pytest.approx(0.0004)
    assert listing[0]["wall_s"] == pytest.approx(0.123)
    assert listing[0]["error_message"] is None

    limited = client.get("/api/v1/investigations?limit=2").json()
    assert [item["question"] for item in limited] == ["Third?", "Second?"]
    assert client.get("/api/v1/investigations?limit=0").status_code == 422
    assert client.get("/api/v1/investigations?limit=101").status_code == 422


def test_unknown_and_malformed_run_ids_return_404(workspace):
    app, _ = workspace["build"]()
    client = _client(app)
    for path in (
        "/api/v1/investigations/web-agent-20260101T000000Z-abcdef",
        "/api/v1/investigations/not-a-run",
        "/api/v1/investigations/..%2F..%2Fetc",
        "/api/v1/investigations/not-a-run/frames/0",
        "/api/v1/investigations/not-a-run/video",
    ):
        response = client.get(path)
        assert response.status_code == 404, (path, response.text)


def test_stale_running_and_missing_result_runs_are_reported_failed(workspace):
    app, _ = workspace["build"](stale_after_s=5.0)
    service = app.state.service
    store = service.store
    client = _client(app)

    def make_run(strategy: str, status: dict[str, Any]) -> RunPaths:
        run_id = store.new_run_id(strategy)
        paths = store.create_run(
            {
                "run_id": run_id,
                "owner": TEST_OWNER_KEY,
                "source": "sample",
                "created_utc": utc_now_iso(),
                "options": {
                    "question": "Is it pink?",
                    "strategy": strategy,
                    "frames": 4,
                    "start_s": None,
                    "end_s": None,
                    "max_steps": 2,
                    "thinking_level": None,
                },
                "video": {
                    "filename": "tiny.mp4",
                    "sample_id": "tiny",
                    "extension": ".mp4",
                    "size_bytes": 10,
                    "browser_playable": True,
                    "probe": {"duration_s": 1.0, "width": 160, "height": 90},
                },
            }
        )
        write_json_atomic(paths.status, status)
        return paths

    stale = make_run(
        "agent",
        {"status": "running", "stage": "investigating", "updated_utc": "2020-01-01T00:00:00+00:00"},
    )
    stale_detail = client.get(f"/api/v1/investigations/{stale.run_id}").json()
    assert stale_detail["status"] == "failed"
    assert stale_detail["stage"] == "failed"
    assert stale_detail["error"]["type"] == "Interrupted"
    assert stale_detail["question"] == "Is it pink?"
    assert stale_detail["video"]["duration_s"] == pytest.approx(1.0)
    assert stale_detail["video_url"] is None
    assert client.get(f"/api/v1/investigations/{stale.run_id}/frames/0").status_code == 404
    assert client.get(f"/api/v1/investigations/{stale.run_id}/video").status_code == 404

    missing = make_run(
        "one_shot",
        {"status": "done", "stage": "done", "updated_utc": utc_now_iso()},
    )
    missing_detail = client.get(f"/api/v1/investigations/{missing.run_id}").json()
    assert missing_detail["status"] == "failed"
    assert missing_detail["error"]["type"] == "MissingResult"

    fresh = make_run(
        "one_shot",
        {"status": "queued", "stage": "queued", "updated_utc": utc_now_iso()},
    )
    fresh_detail = client.get(f"/api/v1/investigations/{fresh.run_id}").json()
    assert fresh_detail["status"] == "queued"
    assert fresh_detail["stage"] == "queued"
    assert fresh_detail["error"] is None
    assert fresh_detail["frames"] == []
    assert fresh_detail["video"]["filename"] == "tiny.mp4"

    listing = client.get("/api/v1/investigations").json()
    assert {item["id"] for item in listing} == {stale.run_id, missing.run_id, fresh.run_id}
