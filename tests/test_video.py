"""Tests for real-video frame extraction (``helios.video``) and --video CLI wiring.

The extraction tests encode tiny clips with PyAV (bundled FFmpeg libraries), so they need no
external ``ffmpeg`` binary; the CLI/freeform tests use fakes.
"""

from __future__ import annotations

import json
from pathlib import Path

import av
import httpx
import pytest
from PIL import Image

from helios import eval_suite
from helios.bench import SmokeCase
from helios.roboflow import RoboflowClient
from helios.video import VideoError, extract_frames, probe_video


def _make_test_video(path: Path, *, seconds: float = 1.0, fps: int = 10) -> Path:
    """Encode a tiny deterministic mpeg4 clip with PyAV (one distinct colour per frame)."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height = 160, 90
        stream.pix_fmt = "yuv420p"
        for index in range(round(seconds * fps)):
            image = Image.new("RGB", (160, 90), ((index * 23) % 256, 40, 160))
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert path.is_file()
    return path


def test_extract_frames_samples_at_requested_fps_and_records_metadata(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    frames, meta = extract_frames(video, fps=5)
    assert len(frames) == 5
    assert all(isinstance(frame, Image.Image) for frame in frames)
    assert [frame.size for frame in frames] == [(160, 90)] * 5
    assert meta["kind"] == "video"
    assert meta["n_frames"] == 5
    assert meta["sample_fps"] == 5
    assert meta["video_name"] == "clip.mp4"
    assert meta["width"] == 160 and meta["height"] == 90
    assert meta["duration_s"] == pytest.approx(1.0, abs=0.05)


def test_extract_frames_caps_with_max_frames(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    frames, meta = extract_frames(video, fps=5, max_frames=2)
    assert len(frames) == 2
    assert meta["n_frames"] == 2


def test_extract_frames_uniform_sample_across_timeline(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    frames, meta = extract_frames(video, n_frames=6)
    # testsrc runs 10 fps for 1 s, so a 6-frame uniform sample is available.
    assert len(frames) == 6
    assert meta["sampling"] == "uniform"
    assert meta["n_frames_target"] == 6
    assert len({frame.tobytes() for frame in frames}) > 1  # genuinely spread over the clip


def test_extract_frames_defaults_to_uniform_sample(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    frames, meta = extract_frames(video)
    assert meta["sampling"] == "uniform"
    assert meta["n_frames_target"] == 12
    assert 1 <= len(frames) <= 12
    assert "sample_fps" not in meta


def test_extract_frames_rejects_conflicting_modes(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    with pytest.raises(ValueError, match="not both"):
        extract_frames(video, fps=5, n_frames=8)


def test_extract_frames_raises_on_missing_file(tmp_path):
    with pytest.raises(VideoError, match="video file not found"):
        extract_frames(tmp_path / "does-not-exist.mp4")


def test_extract_frames_rejects_bad_parameters(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    with pytest.raises(ValueError, match="fps"):
        extract_frames(video, fps=0)
    with pytest.raises(ValueError, match="n_frames"):
        extract_frames(video, n_frames=0)
    with pytest.raises(ValueError, match="max_frames"):
        extract_frames(video, max_frames=0)


def test_probe_video_returns_expected_fields(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    meta = probe_video(video)
    assert meta["width"] == 160
    assert meta["height"] == 90
    assert meta["source_fps"] == pytest.approx(10.0)
    assert meta["duration_s"] == pytest.approx(1.0, abs=0.05)
    assert meta["codec"] == "mpeg4"
    assert meta["video_name"] == "clip.mp4"
    assert meta["frame_count"] == 10


def test_probe_video_returns_empty_dict_for_missing_or_garbage(tmp_path):
    assert probe_video(tmp_path / "missing.mp4") == {}
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"not a video at all")
    assert probe_video(garbage) == {}


def test_extract_frames_records_real_timestamps(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    frames, meta = extract_frames(video, n_frames=5)
    timestamps = meta["timestamps_s"]
    assert len(frames) == len(timestamps) == 5
    assert timestamps == sorted(timestamps)
    # Uniform midpoints of a 1 s clip are 0.1, 0.3, 0.5, 0.7, 0.9; nearest 10 fps frames match.
    assert timestamps == pytest.approx([0.1, 0.3, 0.5, 0.7, 0.9], abs=0.06)
    assert meta["targets_s"] == pytest.approx([0.1, 0.3, 0.5, 0.7, 0.9], abs=1e-3)
    assert meta["start_s"] == 0.0
    assert meta["end_s"] == pytest.approx(1.0, abs=0.05)
    assert meta["window_s"] == pytest.approx(meta["end_s"], abs=1e-6)


def test_extract_frames_window_limits_sampling(tmp_path):
    video = _make_test_video(tmp_path / "clip2s.mp4", seconds=2.0, fps=10)
    frames, meta = extract_frames(video, n_frames=4, start_s=0.5, end_s=1.5)
    assert len(frames) == 4
    assert meta["start_s"] == 0.5
    assert meta["end_s"] == 1.5
    assert meta["window_s"] == 1.0
    assert meta["targets_s"] == pytest.approx([0.625, 0.875, 1.125, 1.375])
    assert all(0.5 <= t <= 1.5 for t in meta["timestamps_s"])
    with pytest.raises(VideoError, match="past the end"):
        extract_frames(video, n_frames=2, start_s=5.0)
    with pytest.raises(ValueError, match="start_s"):
        extract_frames(video, n_frames=2, start_s=-1.0)


def test_extract_frames_max_side_downscales_frames(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    frames, meta = extract_frames(video, n_frames=2, max_side=64)
    assert [frame.size for frame in frames] == [(64, 36)] * 2
    assert meta["frame_width"] == 64 and meta["frame_height"] == 36
    assert meta["width"] == 160 and meta["height"] == 90
    assert meta["max_side"] == 64


def test_extract_frames_dedupe_collapses_repeated_picks(tmp_path):
    video = _make_test_video(tmp_path / "clip.mp4")
    deduped, meta = extract_frames(video, n_frames=20)
    assert len(deduped) == len(meta["timestamps_s"]) <= 10
    assert len(set(meta["timestamps_s"])) == len(meta["timestamps_s"])

    repeated, raw_meta = extract_frames(video, n_frames=20, dedupe=False)
    assert len(repeated) == 20
    assert len(raw_meta["timestamps_s"]) == 20


def test_extract_frames_rejects_garbage_video(tmp_path):
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"not a video at all")
    with pytest.raises(VideoError):
        extract_frames(garbage, n_frames=2)


class AnswerOnly:
    """Strategy that answers without touching the tools (no API calls)."""

    name = "answer_only"

    def answer(self, case, tools):
        return "a photo-realistic answer"


def _client() -> RoboflowClient:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no HTTP calls expected in this test")

    return RoboflowClient(api_key="test-key", transport=httpx.MockTransport(handler))


def test_freeform_case_is_ungraded_and_video_frames_are_used(tmp_path):
    frames = [Image.new("RGB", (8, 8), (i * 30, 0, 0)) for i in range(3)]
    case = SmokeCase(
        case_id="video_demo",
        description="user video",
        category="multi_image",
        scene=None,
        frame_indices=(0, 1, 2),
        question="What colour is the bag?",
        expected="",
        answer_type="freeform",
    )
    source = {"kind": "video", "video_name": "demo.mp4", "n_frames": 3}
    with _client() as client:
        result = eval_suite.run_case(
            AnswerOnly(),
            case,
            client,
            frames=frames,
            source=source,
            ledger=None,
            run_id="r",
            model_id=None,
            max_new_tokens=64,
        )
    assert result["passed"] is None
    assert result["answer_type"] == "freeform"
    assert result["raw_answer"] == "a photo-realistic answer"
    assert result["source"] == source

    doc = eval_suite.run_suite(
        AnswerOnly(),
        client,
        cases=(case,),
        ledger=None,
        case_frames={case.case_id: frames},
        case_sources={case.case_id: source},
        stamp="20260101T000000Z",
    )
    assert doc["summary"]["n_cases"] == 1
    assert doc["summary"]["n_passed"] == 0
    assert doc["summary"]["accuracy"] is None
    assert doc["summary"]["by_category"] == {}
    report = eval_suite.format_report(doc)
    assert "n/a" in report
    assert "Accuracy: n/a" in report


def test_ungraded_cases_do_not_dilute_graded_accuracy():
    ungraded = {
        "case_id": "v",
        "category": "multi_image",
        "observations": [
            {
                "execution_seconds": 0.1,
                "usd": 0.0,
                "credits": 0.0,
                "wall_s": 1.0,
                "provider_reported_timing": True,
            }
        ],
        "passed": None,
        "controller": None,
        "error": None,
    }
    passed = dict(ungraded, case_id="a", passed=True)
    failed = dict(ungraded, case_id="b", passed=False)
    summary = eval_suite._summarize([ungraded, passed, failed])
    assert summary["n_cases"] == 3
    assert summary["n_passed"] == 1
    assert summary["accuracy"] == 0.5
    assert summary["by_category"] == {"multi_image": {"n_cases": 2, "n_passed": 1, "accuracy": 0.5}}


def test_cli_modes_validate_video_flags(monkeypatch, tmp_path):
    # Fake extraction so the CLI can be exercised without ffmpeg or the network.
    fake_frames = [Image.new("RGB", (4, 4), "white")]
    fake_meta = {"kind": "video", "video_name": "demo.mp4", "n_frames": 1}
    monkeypatch.setattr(eval_suite, "extract_frames", lambda *a, **k: (fake_frames, fake_meta))

    def factory(model_id=None):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"inference_id": "inf", "time": 0.04, "response": "The answer is 3."},
                headers={"x-processing-time": "0.05", "x-model-id": "qwen3vl-2b-instruct"},
            )

        return RoboflowClient(
            api_key="test-key", model_id=model_id, transport=httpx.MockTransport(handler)
        )

    monkeypatch.setattr(eval_suite, "RoboflowClient", factory)
    video = tmp_path / "demo.mp4"
    out = tmp_path / "result.json"
    eval_suite.main(
        [
            "--video",
            str(video),
            "--question",
            "How many red circles are in the last frame?",
            "--no-ledger",
            "--out",
            str(out),
        ]
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [case["case_id"] for case in doc["cases"]] == ["video_demo"]
    case = doc["cases"][0]
    assert case["answer_type"] == "freeform"
    assert case["passed"] is None
    assert case["question"] == "How many red circles are in the last frame?"
    assert case["source"] == fake_meta
    assert doc["summary"]["accuracy"] is None


def test_cli_video_argument_validation_cases():
    with pytest.raises(SystemExit):
        eval_suite.main(["--video", "clip.mp4"])
    with pytest.raises(SystemExit):
        eval_suite.main(["--question", "q", "--case", "text_addition"])
    with pytest.raises(SystemExit):
        eval_suite.main(["--video", "clip.mp4", "--question", "q", "--expected", "3"])
    with pytest.raises(SystemExit):
        eval_suite.main(
            [
                "--video",
                "clip.mp4",
                "--question",
                "q",
                "--fps",
                "2",
                "--frames",
                "8",
            ]
        )
    with pytest.raises(SystemExit):
        eval_suite.main(
            [
                "--video",
                "clip.mp4",
                "--question",
                "q",
                "--answer-type",
                "choice",
                "--expected",
                "before",
            ]
        )
