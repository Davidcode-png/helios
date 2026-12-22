from __future__ import annotations

import base64
import copy
import io
import json

import httpx
import pytest
from PIL import Image

from helios import config, eval_suite
from helios.agent import (
    ACTIONS,
    ActionError,
    AgentController,
    AgentError,
    ControllerAction,
    action_schema,
    parse_action,
)
from helios.cost import (
    GEMINI_COST_ASSUMPTIONS,
    ROBOFLOW_COST_ASSUMPTIONS,
    CostLedger,
    gemini_call_cost,
)
from helios.eval_suite import format_report, run_suite
from helios.gemini import GeminiClient, GeminiError, GeminiResponse
from helios.roboflow import RoboflowClient
from helios.synthetic import CASES, frames_for
from helios.tools import FrameTools

CASE_BY_ID = {case.case_id: case for case in CASES}
PROMPT_TOKENS = 100
CANDIDATE_TOKENS = 20
THOUGHT_TOKENS = 5
PER_CALL_USD = gemini_call_cost(
    model="gemini-3.5-flash-lite",
    prompt_tokens=PROMPT_TOKENS,
    candidate_tokens=CANDIDATE_TOKENS,
    thought_tokens=THOUGHT_TOKENS,
)["estimated_usd"]


class FakeGemini:
    model = "gemini-3.5-flash-lite"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, contents, **kwargs) -> GeminiResponse:
        self.calls.append({"contents": copy.deepcopy(list(contents)), **kwargs})
        if not self.replies:
            raise AssertionError("no scripted controller reply left")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return GeminiResponse(
            text=text,
            model_id=self.model,
            response_id=f"resp-{len(self.calls)}",
            finish_reason="STOP",
            prompt_tokens=PROMPT_TOKENS,
            candidate_tokens=CANDIDATE_TOKENS,
            thought_tokens=THOUGHT_TOKENS,
            total_tokens=PROMPT_TOKENS + CANDIDATE_TOKENS + THOUGHT_TOKENS,
            wall_s=0.5,
        )


def _roboflow_handler(answers, seen=None):
    queue = list(answers)
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        text = queue.pop(0)
        return httpx.Response(
            200,
            json={"inference_id": f"inf-{state['n']}", "time": 0.05, "response": text},
            headers={"x-processing-time": "0.05", "x-model-id": "qwen3vl-2b-instruct"},
        )

    return handler


def _roboflow_client(answers, seen=None) -> RoboflowClient:
    return RoboflowClient(
        api_key="test-key",
        transport=httpx.MockTransport(_roboflow_handler(answers, seen)),
        sleep=lambda _: None,
    )


def _tools(case, answers, *, ledger=None, run_id="run", seen=None) -> FrameTools:
    return FrameTools(
        frames_for(case),
        _roboflow_client(answers, seen),
        ledger=ledger,
        run_id=run_id,
    )


def test_parse_action_accepts_each_tool_and_final():
    assert parse_action(
        '{"action": "look", "frame_indices": [2], "prompt": "  count?  "}', n_frames=3
    ) == ControllerAction("look", prompt="count?", frame_indices=(2,))
    assert parse_action(
        '{"action": "storyboard", "frame_indices": [0, 2], "prompt": "compare"}', n_frames=3
    ) == ControllerAction("storyboard", prompt="compare", frame_indices=(0, 2))
    assert parse_action(
        '{"action": "scan", "frame_indices": [0, 1, 2], "prompt": "bag lifted?"}', n_frames=3
    ) == ControllerAction("scan", prompt="bag lifted?", frame_indices=(0, 1, 2))
    assert parse_action(
        '{"action": "ask_text", "prompt": "17+25?", "frame_indices": [9]}', n_frames=0
    ) == ControllerAction("ask_text", prompt="17+25?")
    assert parse_action('{"action": "final", "answer": " 4 "}', n_frames=3) == ControllerAction(
        "final", answer="4"
    )
    assert parse_action(
        '{"action": "final", "answer": "yes"}', n_frames=0, final_only=True
    ) == ControllerAction("final", answer="yes")


@pytest.mark.parametrize(
    ("text", "n_frames", "final_only", "match"),
    [
        ("not json", 3, False, "not valid JSON"),
        ("[1, 2]", 3, False, "JSON object"),
        ('{"action": "zoom"}', 3, False, "action must be one of"),
        ('{"action": "final"}', 3, False, "non-empty string 'answer'"),
        ('{"action": "final", "answer": "   "}', 3, False, "non-empty string 'answer'"),
        ('{"action": "final", "answer": 4}', 3, False, "non-empty string 'answer'"),
        ('{"action": "look", "frame_indices": [0]}', 3, False, "non-empty string 'prompt'"),
        (
            '{"action": "look", "frame_indices": [0, 1], "prompt": "x"}',
            3,
            False,
            "exactly one index",
        ),
        ('{"action": "look", "prompt": "x"}', 3, False, "exactly one index"),
        ('{"action": "storyboard", "frame_indices": [], "prompt": "x"}', 3, False, "at least one"),
        ('{"action": "storyboard", "prompt": "x"}', 3, False, "at least one"),
        ('{"action": "look", "frame_indices": [3], "prompt": "x"}', 3, False, "out of range"),
        ('{"action": "look", "frame_indices": [-1], "prompt": "x"}', 3, False, "out of range"),
        ('{"action": "scan", "frame_indices": "0", "prompt": "x"}', 3, False, "as a list"),
        ('{"action": "scan", "frame_indices": [0.0], "prompt": "x"}', 3, False, "whole numbers"),
        ('{"action": "scan", "frame_indices": [true], "prompt": "x"}', 3, False, "whole numbers"),
        ('{"action": "look", "frame_indices": [0], "prompt": "x"}', 0, False, "needs video frames"),
        (
            '{"action": "storyboard", "frame_indices": [0], "prompt": "x"}',
            0,
            False,
            "needs video frames",
        ),
        (
            '{"action": "look", "frame_indices": [0], "prompt": "x"}',
            3,
            True,
            "no tool calls remain",
        ),
        ('{"action": "final"}', 3, True, "non-empty string 'answer'"),
    ],
)
def test_parse_action_rejects_invalid_replies(text, n_frames, final_only, match):
    with pytest.raises(ActionError, match=match):
        parse_action(text, n_frames=n_frames, final_only=final_only)


def test_action_schemas_expose_tools_and_forced_final():
    schema = action_schema()
    assert schema["properties"]["action"]["enum"] == list(ACTIONS)
    assert schema["required"] == ["action"]
    forced = action_schema(final_only=True)
    assert forced["properties"]["action"]["enum"] == ["final"]
    assert forced["required"] == ["action", "answer"]
    assert list(forced["properties"]) == ["action", "answer"]


def test_agent_uses_all_tools_then_final_and_logs_costs(tmp_path):
    case = CASE_BY_ID["pickup_first_lift"]
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    gemini = FakeGemini(
        [
            {"action": "look", "frame_indices": [4], "prompt": "Is the bag lifted?"},
            {
                "action": "storyboard",
                "frame_indices": [0, 1, 2, 3, 4, 5],
                "prompt": "Which frame is the bag first lifted?",
            },
            {
                "action": "scan",
                "frame_indices": [2, 3, 4],
                "prompt": "Is the bag lifted off the floor?",
            },
            {"action": "ask_text", "prompt": "What is 17 + 25?"},
            {"action": "final", "answer": "4"},
        ]
    )
    seen: list[dict] = []
    tools = _tools(
        case, ["yes", "Frame 4", "no", "no", "yes", "42"], ledger=ledger, run_id="r1", seen=seen
    )
    controller = AgentController(gemini, max_steps=6)

    assert controller.answer(case, tools) == "4"

    assert len(seen) == 6
    assert len(tools.observations) == 6
    assert [o.tool for o in tools.observations] == [
        "look",
        "storyboard",
        "look",
        "look",
        "look",
        "ask_text",
    ]
    assert len(gemini.calls) == 5
    for call in gemini.calls:
        assert call["model"] == "gemini-3.5-flash-lite"
        assert call["temperature"] == 0.0
        assert call["max_output_tokens"] == config.CONTROLLER_MAX_OUTPUT_TOKENS
        assert call["thinking_level"] == "minimal"
    first = gemini.calls[0]
    assert first["response_schema"] == action_schema()
    assert "You are Helios" in first["system_instruction"]
    assert "Frames are numbered 0 to 5." in first["system_instruction"]
    assert first["contents"] == [
        {
            "role": "user",
            "parts": [
                {
                    "text": f"The video is available as 6 frames numbered 0 to 5. You may make at "
                    f"most 5 tool call(s) before your final reply.\n\nQuestion: {case.question}"
                }
            ],
        }
    ]
    last = gemini.calls[4]
    assert last["response_schema"] == action_schema()
    assert "No tool calls remain." not in last["system_instruction"]
    assert [m["role"] for m in last["contents"]] == ["user", "model"] * 4 + ["user"]
    scan_observation = gemini.calls[3]["contents"][6]["parts"][0]["text"]
    assert "  frame 2: no" in scan_observation
    assert "  frame 3: no" in scan_observation
    assert "  frame 4: yes" in scan_observation
    assert "Deterministic yes/no read: yes=[4], no=[2, 3], unclear=none." in scan_observation
    assert last["contents"][8]["parts"][0]["text"].startswith("Observation from ask_text:\n42")
    assert "Tool calls used: 4 of 5." in last["contents"][8]["parts"][0]["text"]

    entries = ledger.entries()
    assert [e.kind for e in entries].count("vlm_call") == 6
    controller_entries = [e for e in entries if e.kind == "controller_call"]
    assert [e.label for e in controller_entries] == [f"step_{i}" for i in range(1, 6)]
    for entry in controller_entries:
        assert entry.run_id == "r1"
        assert entry.model == "gemini-3.5-flash-lite"
        assert entry.prompt_tokens == PROMPT_TOKENS
        assert entry.completion_tokens == CANDIDATE_TOKENS + THOUGHT_TOKENS
        assert entry.usd == pytest.approx(PER_CALL_USD)
        assert entry.meta["provider"] == "google_ai_studio"
        assert entry.meta["pricing"] == "paid_tier_list"
        assert entry.meta["free_tier_eligible"] is True
        assert entry.meta["candidate_tokens"] == CANDIDATE_TOKENS
        assert entry.meta["thought_tokens"] == THOUGHT_TOKENS
        assert entry.meta["thinking_level"] == "minimal"
        assert entry.meta["forced_final"] is False

    trace = controller.last_trace()
    assert trace == {
        "model": "gemini-3.5-flash-lite",
        "thinking_level": "minimal",
        "max_steps": 6,
        "n_steps": 5,
        "n_calls": 5,
        "prompt_tokens": 5 * PROMPT_TOKENS,
        "completion_tokens": 5 * (CANDIDATE_TOKENS + THOUGHT_TOKENS),
        "candidate_tokens": 5 * CANDIDATE_TOKENS,
        "thought_tokens": 5 * THOUGHT_TOKENS,
        "usd": pytest.approx(5 * PER_CALL_USD),
        "steps": trace["steps"],
    }
    assert [s["action"] for s in trace["steps"]] == [
        "look",
        "storyboard",
        "scan",
        "ask_text",
        "final",
    ]
    assert trace["steps"][0]["frame_indices"] == [4]
    assert trace["steps"][0]["prompt"] == "Is the bag lifted?"
    assert trace["steps"][0]["observation"] == "Observation from look at frame 4:\nyes"
    assert trace["steps"][2]["frame_indices"] == [2, 3, 4]
    assert "Deterministic yes/no read" in trace["steps"][2]["observation"]
    assert trace["steps"][4]["answer"] == "4"
    assert trace["steps"][4]["forced_final"] is False
    assert ledger.total_usd() == pytest.approx(tools.usd + trace["usd"])
    assert controller.describe() == {
        "controller_model": "gemini-3.5-flash-lite",
        "max_steps": 6,
        "thinking_level": "minimal",
        "max_controller_output_tokens": config.CONTROLLER_MAX_OUTPUT_TOKENS,
    }


def test_invalid_controller_reply_is_fed_back_and_loop_recovers(tmp_path):
    case = CASE_BY_ID["text_addition"]
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    gemini = FakeGemini(
        [
            "I think the answer is 42.",
            {"action": "look", "frame_indices": [0], "prompt": "x"},
            {"action": "ask_text", "prompt": "What is 17 + 25?"},
            {"action": "final", "answer": "42"},
        ]
    )
    seen: list[dict] = []
    tools = _tools(case, ["42"], ledger=ledger, run_id="r2", seen=seen)
    controller = AgentController(gemini, max_steps=5)

    assert controller.answer(case, tools) == "42"

    assert len(gemini.calls) == 4
    assert "not valid JSON" in gemini.calls[1]["contents"][-1]["parts"][0]["text"]
    second_feedback = gemini.calls[2]["contents"][-1]["parts"][0]["text"]
    assert "needs video frames" in second_feedback
    assert len(seen) == 1
    assert seen[0]["prompt"] == "What is 17 + 25?"
    image = Image.open(io.BytesIO(base64.b64decode(seen[0]["image"]["value"])))
    assert image.size == (64, 64)
    assert len(tools.observations) == 1

    trace = controller.last_trace()
    assert trace["n_steps"] == 4
    assert "not valid JSON" in trace["steps"][0]["error"]
    assert "needs video frames" in trace["steps"][1]["error"]
    assert "action" not in trace["steps"][0]
    assert trace["steps"][2]["observation"] == "Observation from ask_text:\n42"
    assert trace["steps"][3]["action"] == "final"
    entries = ledger.entries()
    assert [e.kind for e in entries].count("controller_call") == 4
    assert [e.kind for e in entries].count("vlm_call") == 1
    assert ledger.total_usd() == pytest.approx(tools.usd + trace["usd"])


def test_last_step_is_forced_to_final(tmp_path):
    case = CASE_BY_ID["single_holding_yes"]
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    gemini = FakeGemini(
        [
            {"action": "look", "frame_indices": [0], "prompt": "holding?"},
            {"action": "final", "answer": "yes"},
        ]
    )
    controller = AgentController(gemini, max_steps=2)
    tools = _tools(case, ["yes"], ledger=ledger)

    assert controller.answer(case, tools) == "yes"

    assert len(gemini.calls) == 2
    assert gemini.calls[0]["response_schema"] == action_schema()
    assert "No tool calls remain" not in gemini.calls[0]["system_instruction"]
    assert gemini.calls[1]["response_schema"] == action_schema(final_only=True)
    assert "No tool calls remain" in gemini.calls[1]["system_instruction"]
    assert "Tool-call budget exhausted" in gemini.calls[1]["contents"][-1]["parts"][0]["text"]
    trace = controller.last_trace()
    assert [s["forced_final"] for s in trace["steps"]] == [False, True]
    assert trace["steps"][1]["answer"] == "yes"
    flags = [e.meta["forced_final"] for e in ledger.entries() if e.kind == "controller_call"]
    assert flags == [False, True]


def test_forced_final_step_that_is_not_final_raises_agent_error(tmp_path):
    case = CASE_BY_ID["single_holding_yes"]
    gemini = FakeGemini([{"action": "look", "frame_indices": [0], "prompt": "holding?"}])
    controller = AgentController(gemini, max_steps=1)
    tools = _tools(case, [])

    with pytest.raises(AgentError, match="no valid final answer"):
        controller.answer(case, tools)
    trace = controller.last_trace()
    assert trace["n_steps"] == 1
    assert "no tool calls remain" in trace["steps"][0]["error"]
    assert trace["steps"][0]["forced_final"] is True
    assert tools.observations == []


def test_final_on_first_step_makes_one_controller_call(tmp_path):
    case = CASE_BY_ID["count_red_last"]
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    gemini = FakeGemini([{"action": "final", "answer": "3"}])
    controller = AgentController(gemini)
    tools = FrameTools(frames_for(case), _roboflow_client([]), ledger=ledger, run_id="r3")

    assert controller.answer(case, tools) == "3"

    assert len(gemini.calls) == 1
    assert gemini.calls[0]["response_schema"] == action_schema()
    assert tools.observations == []
    trace = controller.last_trace()
    assert trace["n_steps"] == 1
    assert trace["n_calls"] == 1
    assert trace["usd"] == pytest.approx(PER_CALL_USD)
    entries = ledger.entries()
    assert [e.kind for e in entries] == ["controller_call"]


def test_controller_constructor_and_describe():
    gemini = FakeGemini([])
    with pytest.raises(ValueError, match="max_steps"):
        AgentController(gemini, max_steps=0)
    with pytest.raises(ValueError, match="max_output_tokens"):
        AgentController(gemini, max_output_tokens=0)
    with pytest.raises(ValueError, match="thinking_level"):
        AgentController(gemini, thinking_level="extreme")
    controller = AgentController(
        gemini,
        model="gemini-3.1-flash-lite",
        max_steps=3,
        max_output_tokens=256,
        thinking_level="low",
    )
    assert controller.model == "gemini-3.1-flash-lite"
    assert controller.describe() == {
        "controller_model": "gemini-3.1-flash-lite",
        "max_steps": 3,
        "thinking_level": "low",
        "max_controller_output_tokens": 256,
    }
    assert controller.last_trace() is None
    assert AgentController(gemini, thinking_level="").thinking_level is None


def test_run_suite_with_agent_strategy_records_controller_trace_and_cost(tmp_path):
    cases = tuple(
        CASE_BY_ID[case_id] for case_id in ("text_addition", "single_holding_no", "count_red_last")
    )
    gemini = FakeGemini(
        [
            {"action": "ask_text", "prompt": "What is 17 + 25?"},
            {"action": "final", "answer": "42"},
            {"action": "look", "frame_indices": [0], "prompt": "holding?"},
            {"action": "final", "answer": "no"},
            {"action": "storyboard", "frame_indices": [0, 1, 2], "prompt": "count red circles"},
            {"action": "final", "answer": "3"},
        ]
    )
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    controller = AgentController(gemini, max_steps=3)
    with _roboflow_client(["42", "no", "3"]) as client:
        doc = run_suite(
            controller,
            client,
            cases=cases,
            ledger=ledger,
            stamp="20260101T000000Z",
        )

    assert doc["schema_version"] == 1
    assert doc["run_id"] == "roboflow-agent-20260101T000000Z"
    assert doc["strategy"] == "agent"
    assert doc["config"] == {
        "model_id": "qwen3vl-2b-instruct",
        "max_new_tokens": config.VLM_MAX_NEW_TOKENS,
        "n_cases_requested": 3,
        "controller_model": "gemini-3.5-flash-lite",
        "max_steps": 3,
        "thinking_level": "minimal",
        "max_controller_output_tokens": config.CONTROLLER_MAX_OUTPUT_TOKENS,
    }
    assert doc["summary"]["n_passed"] == 3
    assert doc["summary"]["accuracy"] == 1.0
    assert doc["summary"]["n_calls"] == 3
    cost = doc["summary"]["cost"]
    assert cost["controller_calls"] == 6
    assert cost["controller_prompt_tokens"] == 6 * PROMPT_TOKENS
    assert cost["controller_completion_tokens"] == 6 * (CANDIDATE_TOKENS + THOUGHT_TOKENS)
    assert cost["controller_thought_tokens"] == 6 * THOUGHT_TOKENS
    assert cost["usd_controller"] == pytest.approx(6 * PER_CALL_USD)
    assert cost["usd_roboflow"] == pytest.approx(3 * 0.0004)
    assert cost["usd"] == pytest.approx(cost["usd_roboflow"] + cost["usd_controller"])
    assert cost["assumptions"] == list(ROBOFLOW_COST_ASSUMPTIONS)
    assert cost["controller_assumptions"] == list(GEMINI_COST_ASSUMPTIONS)
    for case in doc["cases"]:
        assert case["passed"] is True
        assert case["controller"]["n_calls"] == 2
        assert case["controller_usd"] == pytest.approx(2 * PER_CALL_USD)
        assert case["usd"] == pytest.approx(case["observations"][0]["usd"] + 2 * PER_CALL_USD)
    entries = ledger.entries()
    assert [e.kind for e in entries].count("controller_call") == 6
    assert [e.kind for e in entries].count("vlm_call") == 3
    assert {e.run_id for e in entries} == {doc["run_id"]}
    assert ledger.total_usd() == pytest.approx(cost["usd"])
    assert ledger.by_kind()["controller_call"] == pytest.approx(cost["usd_controller"])

    report = format_report(doc)
    lines = report.splitlines()
    assert lines[0] == (
        "Strategy: agent   Model: qwen3vl-2b-instruct   Run: roboflow-agent-20260101T000000Z"
    )
    assert "steps" in lines[2]
    expected_controller_line = (
        "Controller: 6 calls, 600 in / 150 out tokens (incl. 30 thinking), "
        f"est ${round(6 * PER_CALL_USD, 6):.4f} at paid-tier list "
        "(gemini-3.5-flash-lite; free tier $0)"
    )
    assert expected_controller_line in lines
    assert json.loads(json.dumps(doc)) == doc


def test_controller_error_is_recorded_and_auth_error_aborts_suite(tmp_path):
    class FailingGemini:
        model = "gemini-3.5-flash-lite"

        def generate(self, contents, **kwargs):
            raise GeminiError(403, "PERMISSION_DENIED: API key not valid")

    case = CASE_BY_ID["text_addition"]
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    controller = AgentController(FailingGemini(), max_steps=2)
    with _roboflow_client([]) as client:
        doc = run_suite(controller, client, cases=(case,), ledger=ledger, stamp="20260101T000000Z")

    expected_error = {
        "type": "GeminiError",
        "status_code": 403,
        "message": "PERMISSION_DENIED: API key not valid",
    }
    assert doc["cases"][0]["error"] == expected_error
    assert doc["cases"][0]["controller"]["n_calls"] == 0
    assert doc["cases"][0]["controller"]["steps"] == []
    assert doc["aborted"] == {
        "case_id": "text_addition",
        "status_code": 403,
        "message": "PERMISSION_DENIED: API key not valid",
    }
    assert doc["summary"]["n_errors"] == 1
    assert doc["summary"]["cost"]["usd"] == 0.0
    assert doc["summary"]["cost"]["controller_calls"] == 0
    assert ledger.entries() == []


def test_cli_agent_strategy_uses_gemini_controller(tmp_path, monkeypatch, capsys):
    seen: dict = {}

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        body = json.loads(request.content)
        seen["body"] = body
        assert "17 + 25" in body["contents"][0]["parts"][0]["text"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": '{"action": "final", "answer": "42"}'}],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 58,
                },
                "modelVersion": "gemini-3.5-flash-lite",
            },
        )

    def roboflow_factory(model_id=None):
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("no Roboflow call expected")

        return RoboflowClient(
            api_key="k",
            model_id=model_id,
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        )

    def gemini_factory(model=None):
        return GeminiClient(
            api_key="gemini-test-key",
            model=model,
            transport=httpx.MockTransport(gemini_handler),
            sleep=lambda _: None,
        )

    monkeypatch.setattr(eval_suite, "RoboflowClient", roboflow_factory)
    monkeypatch.setattr(eval_suite, "GeminiClient", gemini_factory)
    out = tmp_path / "agent.json"
    ledger_path = tmp_path / "ledger.jsonl"
    eval_suite.main(
        [
            "--strategy",
            "agent",
            "--case",
            "text_addition",
            "--max-steps",
            "2",
            "--ledger",
            str(ledger_path),
            "--out",
            str(out),
        ]
    )
    printed = capsys.readouterr().out
    assert "Strategy: agent" in printed
    assert "Controller: 1 calls, 50 in / 8 out tokens" in printed
    assert f"Result: {out}" in printed

    assert seen["url"].endswith("/v1beta/models/gemini-3.5-flash-lite:generateContent")
    assert seen["key"] == "gemini-test-key"
    assert "gemini-test-key" not in out.read_text(encoding="utf-8")
    assert "gemini-test-key" not in ledger_path.read_text(encoding="utf-8")
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["strategy"] == "agent"
    assert doc["run_id"].startswith("roboflow-agent-")
    assert doc["config"]["controller_model"] == "gemini-3.5-flash-lite"
    assert doc["config"]["max_steps"] == 2
    assert doc["config"]["thinking_level"] == "minimal"
    assert doc["cases"][0]["passed"] is True
    assert doc["cases"][0]["controller"]["steps"][0]["action"] == "final"
    entries = CostLedger(path=ledger_path).entries()
    assert len(entries) == 1
    assert entries[0].kind == "controller_call"
    assert entries[0].meta["provider"] == "google_ai_studio"
    assert entries[0].meta["thinking_level"] == "minimal"
    assert entries[0].prompt_tokens == 50
    assert entries[0].completion_tokens == 8

    with pytest.raises(SystemExit):
        eval_suite.main(["--strategy", "agent", "--max-steps", "0", "--no-ledger"])
