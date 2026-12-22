from __future__ import annotations

import base64
import inspect
import io
import json

import httpx
import pytest
from PIL import Image

from helios import config, eval_suite
from helios.bench import SmokeCase
from helios.cost import ROBOFLOW_COST_ASSUMPTIONS, CostLedger
from helios.eval_suite import OneShotBaseline, format_report, run_suite
from helios.roboflow import RoboflowClient
from helios.synthetic import CASES

CUSTOM_CASES = (
    SmokeCase(
        case_id="add",
        description="text arithmetic",
        category="text",
        scene=None,
        frame_indices=(),
        question="What is 17 + 25? Answer with only the number.",
        expected="42",
        answer_type="integer",
    ),
    SmokeCase(
        case_id="holding",
        description="single frame yes/no",
        category="single_image",
        scene="pickup",
        frame_indices=(2,),
        question="Is the person holding a bag in this image? Answer with only yes or no.",
        expected="no",
        answer_type="yes_no",
    ),
    SmokeCase(
        case_id="circles",
        description="few-frame count",
        category="multi_image",
        scene="circles",
        frame_indices=(0, 1, 2),
        question="How many red circles are in the last frame? Answer with only a number.",
        expected="3",
        answer_type="integer",
    ),
)


class Recorder:
    def __init__(self, *, text="42", single="no", multi="3", errors=None):
        self.answers = {"text": text, "single": single, "multi": multi}
        self.errors = errors or {}
        self.requests: list[dict] = []
        self.images: list[Image.Image] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["prompt"]
        if "17 + 25" in prompt:
            kind = "text"
        elif "holding a bag" in prompt:
            kind = "single"
        else:
            kind = "multi"
        self.requests.append(
            {"kind": kind, "body": body, "auth": request.headers.get("authorization")}
        )
        self.images.append(
            Image.open(io.BytesIO(base64.b64decode(body["image"]["value"]))).convert("RGB")
        )
        if kind in self.errors:
            return self.errors[kind]
        return httpx.Response(
            200,
            json={
                "inference_id": f"inf-{len(self.requests)}",
                "time": 0.04,
                "response": self.answers[kind],
            },
            headers={"x-processing-time": "0.05", "x-model-id": "qwen3vl-2b-instruct"},
        )


def _client(recorder: Recorder) -> RoboflowClient:
    return RoboflowClient(
        api_key="test-key",
        transport=httpx.MockTransport(recorder),
        sleep=lambda _: None,
    )


def test_runner_defaults_to_the_synthetic_suite():
    assert inspect.signature(run_suite).parameters["cases"].default is CASES
    assert OneShotBaseline.name == "one_shot"


def test_one_shot_uses_text_look_and_storyboard_per_category(tmp_path):
    recorder = Recorder()
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    with _client(recorder) as client:
        doc = run_suite(
            OneShotBaseline(), client, cases=CUSTOM_CASES, ledger=ledger, stamp="20260101T000000Z"
        )

    assert doc["schema_version"] == 1
    assert doc["run_id"] == "roboflow-one_shot-20260101T000000Z"
    assert doc["strategy"] == "one_shot"
    assert doc["provider"] == "roboflow_serverless"
    assert doc["base_url"] == "https://serverless.roboflow.com"
    assert doc["config"] == {
        "model_id": "qwen3vl-2b-instruct",
        "max_new_tokens": config.VLM_MAX_NEW_TOKENS,
        "n_cases_requested": 3,
    }
    assert doc["aborted"] is None
    assert [request["kind"] for request in recorder.requests] == ["text", "single", "multi"]
    assert all(request["auth"] == "Bearer test-key" for request in recorder.requests)
    assert recorder.requests[0]["body"]["prompt"] == CUSTOM_CASES[0].question
    assert recorder.requests[1]["body"]["prompt"] == CUSTOM_CASES[1].question
    assert recorder.requests[2]["body"]["prompt"] == CUSTOM_CASES[2].question
    assert recorder.images[0].size == (64, 64)
    assert recorder.images[1].size == (448, 256)
    assert recorder.images[2].size == (3 * 448 + 4 * 8, 256 + 26 + 2 * 8)

    by_id = {case["case_id"]: case for case in doc["cases"]}
    assert by_id["add"]["observations"][0]["tool"] == "ask_text"
    assert by_id["add"]["observations"][0]["frame_indices"] == []
    assert by_id["holding"]["observations"][0]["tool"] == "look"
    assert by_id["holding"]["observations"][0]["frame_indices"] == [0]
    assert by_id["circles"]["observations"][0]["tool"] == "storyboard"
    assert by_id["circles"]["observations"][0]["frame_indices"] == [0, 1, 2]
    assert all(case["passed"] for case in doc["cases"])


def test_run_suite_summary_and_cost_math(tmp_path):
    recorder = Recorder(multi="5")
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    with _client(recorder) as client:
        doc = run_suite(
            OneShotBaseline(), client, cases=CUSTOM_CASES, ledger=ledger, stamp="20260101T000000Z"
        )

    summary = doc["summary"]
    assert summary["n_cases"] == 3
    assert summary["n_passed"] == 2
    assert summary["accuracy"] == pytest.approx(0.6667)
    assert summary["n_errors"] == 0
    assert summary["by_category"] == {
        "text": {"n_cases": 1, "n_passed": 1, "accuracy": 1.0},
        "single_image": {"n_cases": 1, "n_passed": 1, "accuracy": 1.0},
        "multi_image": {"n_cases": 1, "n_passed": 0, "accuracy": 0.0},
    }
    assert summary["n_calls"] == 3
    assert summary["provider_execution_seconds"] == pytest.approx(0.15)
    assert summary["call_wall_s"]["n"] == 3
    cost = summary["cost"]
    assert cost["basis"] == "estimate"
    assert cost["provider_reported_timing"] is True
    assert cost["credits"] == pytest.approx(0.0003)
    assert cost["usd"] == pytest.approx(0.0012)
    assert cost["usd_per_credit"] == 4.0
    assert cost["free_tier_credits_per_month"] == 10.0
    assert cost["assumptions"] == list(ROBOFLOW_COST_ASSUMPTIONS)

    circles = doc["cases"][2]
    assert circles["raw_answer"] == "5"
    assert circles["answer"] == "5"
    assert circles["expected"] == "3"
    assert circles["passed"] is False
    assert circles["error"] is None
    assert circles["n_calls"] == 1
    assert circles["credits"] == pytest.approx(0.0001)
    assert circles["usd"] == pytest.approx(0.0004)
    observation = circles["observations"][0]
    assert observation["tool"] == "storyboard"
    assert observation["seconds_basis"] == "x-processing-time_header"
    assert observation["execution_seconds"] == pytest.approx(0.05)
    assert observation["credits"] == pytest.approx(0.0001)
    assert observation["usd"] == pytest.approx(0.0004)
    assert observation["inference_id"] == "inf-3"

    entries = ledger.entries()
    assert len(entries) == 3
    assert {entry.run_id for entry in entries} == {doc["run_id"]}
    assert [entry.label for entry in entries] == ["ask_text", "look", "storyboard"]
    assert ledger.total_usd() == pytest.approx(summary["cost"]["usd"])
    assert ledger.roboflow_credits() == pytest.approx(summary["cost"]["credits"])
    assert json.loads(json.dumps(doc)) == doc


def test_case_error_is_recorded_and_suite_continues(tmp_path):
    recorder = Recorder(errors={"single": httpx.Response(400, json={"message": "bad image"})})
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    with _client(recorder) as client:
        doc = run_suite(OneShotBaseline(), client, cases=CUSTOM_CASES, ledger=ledger)

    assert doc["aborted"] is None
    assert doc["summary"]["n_cases"] == 3
    assert doc["summary"]["n_passed"] == 2
    assert doc["summary"]["n_errors"] == 1
    assert doc["summary"]["by_category"]["single_image"] == {
        "n_cases": 1,
        "n_passed": 0,
        "accuracy": 0.0,
    }
    failed = doc["cases"][1]
    assert failed["passed"] is False
    assert failed["raw_answer"] == ""
    assert failed["answer"] == ""
    assert failed["observations"] == []
    assert failed["n_calls"] == 0
    assert failed["credits"] == 0.0
    assert failed["usd"] == 0.0
    assert failed["error"] == {
        "type": "RoboflowError",
        "status_code": 400,
        "message": "bad image",
    }
    assert len(ledger.entries()) == 2


def test_auth_error_aborts_the_suite(tmp_path):
    recorder = Recorder(errors={"text": httpx.Response(401, json={"message": "unauthorized"})})
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    with _client(recorder) as client:
        doc = run_suite(OneShotBaseline(), client, cases=CUSTOM_CASES, ledger=ledger)

    assert doc["aborted"] == {"case_id": "add", "status_code": 401, "message": "unauthorized"}
    assert len(doc["cases"]) == 1
    assert len(recorder.requests) == 1
    assert doc["summary"]["n_cases"] == 1
    assert doc["summary"]["n_passed"] == 0
    assert doc["summary"]["n_errors"] == 1
    assert doc["summary"]["n_calls"] == 0
    assert ledger.entries() == []


def test_unexpected_strategy_exception_is_recorded():
    class Broken:
        name = "broken"

        def answer(self, case, tools):
            raise RuntimeError("boom")

    recorder = Recorder()
    doc = eval_suite.run_case(
        Broken(),
        CUSTOM_CASES[0],
        _client(recorder),
        ledger=None,
        run_id="r",
        model_id=None,
        max_new_tokens=64,
    )
    assert doc["passed"] is False
    assert doc["error"] == {"type": "RuntimeError", "message": "boom"}


def test_format_report_rows_summary_and_truncation():
    long_answer = "x" * 60
    recorder = Recorder(multi=long_answer)
    with _client(recorder) as client:
        doc = run_suite(
            OneShotBaseline(), client, cases=CUSTOM_CASES, ledger=None, stamp="20260101T000000Z"
        )
    report = format_report(doc)
    lines = report.splitlines()
    assert lines[0] == (
        "Strategy: one_shot   Model: qwen3vl-2b-instruct   Run: roboflow-one_shot-20260101T000000Z"
    )
    assert any(line.startswith("add") and line.split()[2] == "yes" for line in lines)
    assert any(line.startswith("circles") and line.split()[2] == "no" for line in lines)
    row = next(line for line in lines if line.startswith("circles"))
    # the table cell shows the compacted answer (23 chars + "...") …
    assert "xxxxxxxxxxxxxxxxxxxxxxx..." in row
    # … and the full reply is never lost: it is printed in the "Full answers" section.
    assert "Full answers" in report
    assert f"  circles: {long_answer}" in report
    assert "Accuracy: 2/3 (66.7%)" in lines
    assert "  text 1/1   single_image 1/1   multi_image 0/1" in lines
    assert "Estimated cost: $0.0012 (0.0003 credits at $4.00/credit" in report
    assert "ABORTED" not in report

    doc["aborted"] = {"case_id": "add", "status_code": 401, "message": "unauthorized"}
    assert format_report(doc).endswith("ABORTED after add: unauthorized")


def test_format_report_flags_truncated_final_answer():
    recorder = Recorder()
    with _client(recorder) as client:
        doc = run_suite(OneShotBaseline(), client, cases=(CUSTOM_CASES[0],), ledger=None)
    case = doc["cases"][0]
    case["controller"] = {
        "model": "gemini-3.5-flash-lite",
        "n_calls": 1,
        "steps": [
            {
                "step": 1,
                "action": "final",
                "answer": "42",
                "finish_reason": "MAX_TOKENS",
                "truncated": True,
            }
        ],
    }
    report = format_report(doc)
    assert "Full answers" not in report  # short answer, nothing to show
    assert "[final answer truncated by MAX_TOKENS]" in report
    assert any(step.get("truncated") for step in case["controller"]["steps"])


def test_cli_main_runs_subset_writes_result_and_ledger(tmp_path, monkeypatch, capsys):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        text = "42" if "17 + 25" in body["prompt"] else "yes"
        return httpx.Response(
            200,
            json={"inference_id": "inf", "time": 0.04, "response": text},
            headers={"x-processing-time": "0.05"},
        )

    def factory(model_id=None):
        return RoboflowClient(
            api_key="test-key", model_id=model_id, transport=httpx.MockTransport(handler)
        )

    monkeypatch.setattr(eval_suite, "RoboflowClient", factory)
    out = tmp_path / "result.json"
    eval_suite.main(
        [
            "--case",
            "text_addition",
            "--case",
            "single_holding_yes",
            "--no-ledger",
            "--out",
            str(out),
        ]
    )
    printed = capsys.readouterr().out
    assert "Accuracy: 2/2 (100.0%)" in printed
    assert "text 1/1   single_image 1/1" in printed
    assert f"Result: {out}" in printed
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["run_id"].startswith("roboflow-one_shot-")
    assert [case["case_id"] for case in doc["cases"]] == ["text_addition", "single_holding_yes"]
    assert doc["summary"]["n_passed"] == 2
    assert doc["config"]["n_cases_requested"] == 2

    ledger_path = tmp_path / "ledger.jsonl"
    eval_suite.main(
        ["--case", "text_addition", "--ledger", str(ledger_path), "--out", str(tmp_path / "b.json")]
    )
    entries = CostLedger(path=ledger_path).entries()
    assert len(entries) == 1
    assert entries[0].label == "ask_text"
    assert entries[0].run_id.startswith("roboflow-one_shot-")
    assert entries[0].meta["provider"] == "roboflow_serverless"


def test_cli_rejects_unknown_case_id():
    with pytest.raises(SystemExit):
        eval_suite.main(["--case", "not_a_case", "--no-ledger"])
