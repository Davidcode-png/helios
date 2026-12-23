"""Tests for ``helios.investigate.run_investigation`` (strategy loop, cost, partial failures)."""

from __future__ import annotations

from typing import Any

import pytest
from PIL import Image

from helios.agent import AgentError
from helios.cost import CostLedger
from helios.gemini import GeminiError
from helios.investigate import run_investigation
from helios.roboflow import LMMResponse, RoboflowError

FRAMES = [Image.new("RGB", (48, 32), (index * 20, 10, 10)) for index in range(3)]
TIMESTAMPS = [0.0, 2.5, 4.0]


class FakeVLM:
    """Minimal Roboflow stand-in that records every ``lmm`` call."""

    model_id = "qwen3vl-2b-instruct"

    def __init__(
        self,
        answers: list[str] | None = None,
        errors: list[Exception | None] | None = None,
    ):
        self.answers = list(answers or [])
        self.errors = list(errors or [])
        self.calls: list[dict[str, Any]] = []

    def lmm(
        self,
        image: Image.Image | None,
        prompt: str,
        *,
        model_id: str | None = None,
        max_new_tokens: int = 512,
    ) -> LMMResponse:
        self.calls.append(
            {
                "prompt": prompt,
                "image_size": None if image is None else image.size,
                "model_id": model_id,
                "max_new_tokens": max_new_tokens,
            }
        )
        error = self.errors.pop(0) if self.errors else None
        if error is not None:
            raise error
        text = self.answers.pop(0) if self.answers else "yes"
        return LMMResponse(
            text=text,
            model_id="qwen3vl-2b-instruct",
            inference_id=f"inf-{len(self.calls)}",
            provider_time_s=0.04,
            processing_time_s=0.05,
            wall_s=0.2,
            image_size=(48, 32),
            attempts=1,
        )


class LookAtFrameOne:
    """Single tool call; echoes the timestamped frame label into the prompt."""

    name = "one_shot"

    def __init__(self):
        self.case = None

    def answer(self, case, tools):
        self.case = case
        observation = tools.look(1, f"Describe {tools.frame_label(1)}. Answer yes or no.")
        return f"  {observation.answer}  "


class FailingAfterOneLook:
    name = "one_shot"

    def answer(self, case, tools):
        tools.look(0, "Is the first frame red? Answer with only yes or no.")
        return tools.look(1, "Is the second frame blue? Answer with only yes or no.").answer


class RaisingStrategy:
    name = "agent"

    def __init__(self, exc: Exception, trace: dict[str, Any] | None = None):
        self.exc = exc
        self._trace = trace

    def answer(self, case, tools):
        raise self.exc

    def last_trace(self):
        return self._trace

    def describe(self):
        return {"controller_model": "gemini-test", "max_steps": 4}


class TextAndDescribe:
    """Mimics an agent strategy with a controller trace to aggregate controller cost."""

    name = "agent"

    def answer(self, case, tools):
        tools.ask_text("Say yes.")
        return "final answer"

    def last_trace(self):
        return {
            "model": "gemini-test",
            "n_calls": 2,
            "n_steps": 2,
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "candidate_tokens": 20,
            "thought_tokens": 10,
            "usd": 0.0012,
            "steps": [],
        }

    def describe(self):
        return {"controller_model": "gemini-test", "max_steps": 4, "thinking_level": "minimal"}


def test_run_investigation_records_answer_cost_and_timestamped_prompt(tmp_path):
    client = FakeVLM(answers=["Yes."])
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    strategy = LookAtFrameOne()

    doc = run_investigation(
        FRAMES,
        question="  Is it red?  ",
        strategy=strategy,
        client=client,
        timestamps_s=TIMESTAMPS,
        ledger=ledger,
        run_id="web-one_shot-test",
        max_new_tokens=128,
        case_id="clip",
    )

    assert doc["schema_version"] == 1
    assert doc["kind"] == "video_investigation"
    assert doc["run_id"] == "web-one_shot-test"
    assert doc["strategy"] == "one_shot"
    assert doc["model_id"] == "qwen3vl-2b-instruct"
    assert doc["case_id"] == "clip"
    assert doc["question"] == "Is it red?"
    assert doc["answer"] == "Yes."
    assert doc["error"] is None
    assert doc["timestamps_s"] == [0.0, 2.5, 4.0]
    assert doc["started_utc"].endswith("+00:00")

    assert client.calls[0]["prompt"] == "Describe Frame 1 (2.50s). Answer yes or no."
    assert client.calls[0]["max_new_tokens"] == 128
    assert client.calls[0]["image_size"] == (48, 32)

    assert doc["n_calls"] == 1
    assert doc["credits"] == pytest.approx(0.0001)
    assert doc["usd"] == pytest.approx(0.0004)
    assert doc["usd_roboflow"] == pytest.approx(0.0004)
    assert doc["usd_controller"] == 0.0
    assert doc["cost"]["basis"] == "estimate"
    assert doc["cost"]["provider_reported_timing"] is True
    assert doc["cost"]["controller_calls"] == 0
    assert doc["cost"]["usd_per_credit"] == 4.0
    assert doc["observations"][0]["tool"] == "look"
    assert doc["observations"][0]["frame_indices"] == [1]
    assert doc["observations"][0]["answer"] == "Yes."

    entries = ledger.entries()
    assert len(entries) == 1
    assert entries[0].run_id == "web-one_shot-test"
    assert entries[0].label == "look"
    assert ledger.total_usd() == pytest.approx(0.0004)


def test_run_investigation_without_timestamps_uses_plain_frame_labels():
    client = FakeVLM(answers=["no"])
    doc = run_investigation(FRAMES, question="Is it red?", strategy=LookAtFrameOne(), client=client)
    assert client.calls[0]["prompt"] == "Describe Frame 1. Answer yes or no."
    assert doc["timestamps_s"] is None
    assert doc["usd"] == pytest.approx(0.0004)


def test_run_investigation_aggregates_controller_trace_and_config():
    client = FakeVLM(answers=["yes"])
    doc = run_investigation(
        FRAMES, question="Is it red?", strategy=TextAndDescribe(), client=client
    )
    assert doc["answer"] == "final answer"
    assert doc["usd_roboflow"] == pytest.approx(0.0004)
    assert doc["usd_controller"] == pytest.approx(0.0012)
    assert doc["usd"] == pytest.approx(0.0016)
    assert doc["cost"]["controller_calls"] == 2
    assert doc["cost"]["controller_prompt_tokens"] == 120
    assert doc["cost"]["controller_completion_tokens"] == 30
    assert doc["cost"]["controller_thought_tokens"] == 10
    assert doc["strategy_config"] == {
        "controller_model": "gemini-test",
        "max_steps": 4,
        "thinking_level": "minimal",
    }
    assert doc["controller"]["n_calls"] == 2
    assert doc["observations"][0]["tool"] == "ask_text"
    assert doc["observations"][0]["frame_indices"] == []


def test_run_investigation_keeps_partial_observations_on_roboflow_error(tmp_path):
    error = RoboflowError(429, "monthly credits exhausted")
    client = FakeVLM(errors=[None, error])
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")

    doc = run_investigation(
        FRAMES,
        question="Is the second frame blue?",
        strategy=FailingAfterOneLook(),
        client=client,
        ledger=ledger,
        run_id="run-1",
    )

    assert doc["answer"] == ""
    assert doc["error"] == {
        "type": "RoboflowError",
        "status_code": 429,
        "message": "monthly credits exhausted",
    }
    assert doc["n_calls"] == 1
    assert [observation["answer"] for observation in doc["observations"]] == ["yes"]
    # Only the successful call is billed and written to the ledger.
    assert doc["usd"] == pytest.approx(0.0004)
    assert len(ledger.entries()) == 1


def test_run_investigation_records_gemini_error_with_status_code():
    doc = run_investigation(
        FRAMES,
        question="Is it red?",
        strategy=RaisingStrategy(GeminiError(429, "rate limited")),
        client=FakeVLM(),
    )
    assert doc["error"] == {
        "type": "GeminiError",
        "status_code": 429,
        "message": "rate limited",
    }
    assert doc["answer"] == ""
    assert doc["observations"] == []
    assert doc["usd"] == 0.0


def test_run_investigation_records_agent_error_and_truncates_message():
    long_message = "x" * 400
    trace = {
        "n_calls": 1,
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "thought_tokens": 0,
        "usd": 0.0,
    }
    doc = run_investigation(
        FRAMES,
        question="Is it red?",
        strategy=RaisingStrategy(AgentError(long_message), trace=trace),
        client=FakeVLM(),
    )
    assert doc["error"]["type"] == "AgentError"
    assert doc["error"]["status_code"] is None
    assert len(doc["error"]["message"]) == 300
    assert doc["controller"] == trace
    assert doc["strategy_config"] == {"controller_model": "gemini-test", "max_steps": 4}


def test_run_investigation_validates_inputs():
    with pytest.raises(ValueError, match="question"):
        run_investigation(FRAMES, question="   ", strategy=LookAtFrameOne(), client=FakeVLM())
    with pytest.raises(ValueError, match="at least one frame"):
        run_investigation([], question="Is it red?", strategy=LookAtFrameOne(), client=FakeVLM())
