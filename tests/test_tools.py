from __future__ import annotations

import pytest
from PIL import Image

from helios.answers import parse_yes_no
from helios.cost import CostLedger
from helios.roboflow import LMMResponse
from helios.tools import FrameTools


class FakeClient:
    base_url = "https://serverless.roboflow.com"
    model_id = "qwen3vl-2b-instruct"

    def __init__(
        self,
        texts: list[str] | None = None,
        *,
        processing_time_s: float | None = 0.05,
        provider_time_s: float | None = 0.04,
        wall_s: float = 0.5,
    ):
        self.texts = list(texts or ["ok"])
        self.processing_time_s = processing_time_s
        self.provider_time_s = provider_time_s
        self.wall_s = wall_s
        self.calls: list[dict] = []

    def lmm(self, image, prompt, *, model_id=None, max_new_tokens=128) -> LMMResponse:
        self.calls.append(
            {
                "image": image,
                "prompt": prompt,
                "model_id": model_id,
                "max_new_tokens": max_new_tokens,
            }
        )
        text = self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]
        return LMMResponse(
            text=text,
            model_id=model_id or self.model_id,
            inference_id=f"inf-{len(self.calls)}",
            provider_time_s=self.provider_time_s,
            processing_time_s=self.processing_time_s,
            wall_s=self.wall_s,
            image_size=None,
            attempts=1,
        )


def _frames(n: int = 6) -> list[Image.Image]:
    return [Image.new("RGB", (448, 256), (10 * i, 20, 30)) for i in range(n)]


def test_look_records_observation_and_ledger_entry(tmp_path):
    client = FakeClient(["yes"])
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    frames = _frames()
    tools = FrameTools(frames, client, ledger=ledger, run_id="r1", max_new_tokens=32)

    observation = tools.look(1, "Is it dark?")

    assert client.calls == [
        {"image": frames[1], "prompt": "Is it dark?", "model_id": None, "max_new_tokens": 32}
    ]
    assert observation.tool == "look"
    assert observation.answer == "yes"
    assert observation.frame_indices == (1,)
    assert observation.model_id == "qwen3vl-2b-instruct"
    assert observation.inference_id == "inf-1"
    assert observation.execution_seconds == pytest.approx(0.05)
    assert observation.credits == pytest.approx(0.05 * 0.002)
    assert observation.usd == pytest.approx(0.05 * 0.002 * 4.0)
    assert tools.credits == pytest.approx(observation.credits)
    assert tools.usd == pytest.approx(observation.usd)

    entries = ledger.entries()
    assert len(entries) == 1
    entry = entries[0]
    assert entry.run_id == "r1"
    assert entry.kind == "vlm_call"
    assert entry.label == "look"
    assert entry.model == "qwen3vl-2b-instruct"
    assert entry.usd == pytest.approx(0.0004)
    assert entry.wall_seconds == 0.5
    assert entry.meta["provider"] == "roboflow_serverless"
    assert entry.meta["basis"] == "estimate"
    assert entry.meta["credits"] == pytest.approx(0.0001)
    assert entry.meta["execution_seconds"] == pytest.approx(0.05)
    assert entry.meta["seconds_basis"] == "x-processing-time_header"
    assert entry.meta["provider_reported_timing"] is True
    assert entry.meta["frame_indices"] == [1]
    assert entry.meta["n_frames"] == 1
    assert entry.meta["inference_id"] == "inf-1"
    assert entry.meta["attempts"] == 1
    assert ledger.roboflow_credits() == pytest.approx(0.0001)

    as_dict = observation.to_dict()
    assert as_dict["tool"] == "look"
    assert as_dict["frame_indices"] == [1]
    assert as_dict["credits"] == pytest.approx(0.0001)
    assert as_dict["usd"] == pytest.approx(0.0004)


def test_ask_text_sends_no_image_and_logs_no_frames(tmp_path):
    client = FakeClient(["42"])
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    tools = FrameTools([], client, ledger=ledger, run_id="r1")

    observation = tools.ask_text("What is 17 + 25?")

    sent = client.calls[0]
    assert sent["image"] is None
    assert sent["prompt"] == "What is 17 + 25?"
    assert observation.tool == "ask_text"
    assert observation.frame_indices == ()
    entry = ledger.entries()[0]
    assert entry.label == "ask_text"
    assert entry.meta["frame_indices"] == []
    assert entry.meta["n_frames"] == 0


def test_storyboard_composes_labelled_sheet_with_defaults_and_custom_layout():
    client = FakeClient(["Frame 4"])
    tools = FrameTools(_frames(), client)

    observation = tools.storyboard([0, 1, 2, 3, 4, 5], "Which frame?")

    sheet = client.calls[0]["image"]
    assert sheet.size == (3 * 448 + 4 * 8, 2 * (256 + 26) + 3 * 8)
    assert observation.tool == "storyboard"
    assert observation.frame_indices == (0, 1, 2, 3, 4, 5)
    assert client.calls[0]["prompt"] == "Which frame?"

    tools.storyboard([1, 3], "Compare", labels=["A", "B"], cols=1)
    stacked = client.calls[1]["image"]
    assert stacked.size == (448 + 2 * 8, 2 * (256 + 26) + 3 * 8)
    assert tools.observations[-1].frame_indices == (1, 3)


def test_tools_without_ledger_still_record_observations():
    client = FakeClient(["no"], processing_time_s=None, provider_time_s=0.2)
    tools = FrameTools(_frames(2), client)

    observation = tools.look(0, "Is it red?")

    assert observation.cost["seconds_basis"] == "response_body_time"
    assert observation.cost["provider_reported_timing"] is True
    assert observation.execution_seconds == pytest.approx(0.2)
    assert len(tools.observations) == 1


def test_scan_asks_each_frame_and_adds_answer_format():
    client = FakeClient(["yes", "no", "yes"])
    tools = FrameTools(_frames(3), client)

    observations = tools.scan([0, 1, 2], "Is the bag lifted?")

    assert [o.frame_indices for o in observations] == [(0,), (1,), (2,)]
    assert [parse_yes_no(o.answer) for o in observations] == [True, False, True]
    assert client.calls[0]["prompt"] == "Is the bag lifted? Answer with only yes or no."
    for observation in observations:
        assert observation.tool == "look"

    tools.scan([0, 1], "Is the person holding it? Answer with only yes or no.")
    assert client.calls[-1]["prompt"] == "Is the person holding it? Answer with only yes or no."


def test_frame_label_includes_timestamps_only_when_given():
    client = FakeClient(["ok"])
    timed = FrameTools(_frames(3), client, timestamps_s=[0.0, 2.5, 4.0])
    assert timed.frame_label(1) == "Frame 1 (2.50s)"
    assert timed.timestamps_s == (0.0, 2.5, 4.0)
    plain = FrameTools(_frames(3), client)
    assert plain.frame_label(1) == "Frame 1"
    assert plain.timestamps_s is None


def test_storyboard_with_timestamps_scales_labels_for_large_frames():
    client = FakeClient(["ok"])
    frames = [Image.new("RGB", (640, 360), (i * 10, 0, 0)) for i in range(6)]
    tools = FrameTools(frames, client, timestamps_s=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    tools.storyboard([0, 2, 5], "When?", cols=3)
    sheet = client.calls[0]["image"]
    bar = round(640 * 0.055)
    assert sheet.size == (3 * 640 + 4 * 8, 360 + bar + 2 * 8)

    small = FrameTools(_frames(3), client)
    small.storyboard([0, 1, 2], "Which?")
    assert client.calls[1]["image"].size == (3 * 448 + 4 * 8, 256 + 26 + 2 * 8)


def test_timestamps_length_must_match_frames():
    with pytest.raises(ValueError, match="timestamps_s"):
        FrameTools(_frames(2), FakeClient(), timestamps_s=[0.0])
