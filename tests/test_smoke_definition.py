from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from helios import synthetic
from helios.bench import to_jsonable
from helios.cost import CostLedger, GpuJobTiming
from modal_app import smoke


def test_cases_have_unique_ids_and_cover_every_category_and_answer_type():
    ids = [case.case_id for case in synthetic.CASES]
    assert len(ids) == len(set(ids))
    assert {case.category for case in synthetic.CASES} == {"text", "single_image", "multi_image"}
    assert {case.answer_type for case in synthetic.CASES} == {"integer", "yes_no", "choice"}
    for case in synthetic.CASES:
        assert case.description
        assert "Answer with only" in case.question


def test_each_case_accepts_its_expected_answer_and_has_matching_frames():
    for case in synthetic.CASES:
        assert case.validate(case.expected), case.case_id
        frames = synthetic.frames_for(case)
        assert len(frames) == len(case.frame_indices)
        if case.category == "text":
            assert case.scene is None
            assert case.frame_indices == ()
            assert frames == []
            continue
        assert case.scene is not None
        assert all(frame.size == (synthetic.FRAME_W, synthetic.FRAME_H) for frame in frames)
        if case.category == "single_image":
            assert len(frames) == 1
        else:
            assert len(frames) >= 2
        assert len(set(case.frame_indices)) == len(case.frame_indices)
        if case.answer_type == "choice":
            assert case.expected in case.options


def test_each_validator_rejects_a_plausible_wrong_answer():
    wrong = {"integer": "99", "yes_no": None, "choice": None}
    for case in synthetic.CASES:
        if case.answer_type == "integer":
            assert not case.validate(wrong["integer"]), case.case_id
        elif case.answer_type == "yes_no":
            opposite = "no" if case.expected == "yes" else "yes"
            assert not case.validate(opposite), case.case_id
        else:
            other = next(option for option in case.options if option != case.expected)
            assert not case.validate(other), case.case_id


def test_scenes_are_deterministic_and_cached():
    assert synthetic.scene_frames("pickup", (4,))[0] is synthetic.scene_frames("pickup", (4,))[0]
    assert len(synthetic._scene("pickup")) == 6
    assert len(synthetic._scene("circles")) == 3
    first = synthetic.pickup_scene()
    second = synthetic.pickup_scene()
    assert [frame.tobytes() for frame in first] == [frame.tobytes() for frame in second]
    assert len({frame.tobytes() for frame in first}) == 6
    with pytest.raises(KeyError):
        synthetic._scene("missing")


def test_chat_messages_image_parts_precede_text_and_text_only_uses_string_content():
    frames = synthetic.scene_frames("circles", (0, 1, 2))
    messages = synthetic.chat_messages("How many red circles?", frames)
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    parts = messages[0]["content"]
    assert [part["type"] for part in parts] == ["image_url", "image_url", "image_url", "text"]
    assert all(part["image_url"]["url"].startswith("data:image/png;base64,") for part in parts[:-1])
    assert parts[-1]["text"] == "How many red circles?"
    assert synthetic.chat_messages("17 + 25?", []) == [{"role": "user", "content": "17 + 25?"}]


def test_warmups_cover_each_modality_and_do_not_reuse_test_prompts():
    assert [spec[0] for spec in smoke.WARMUP_SPECS] == ["text", "single_image", "multi_image"]
    test_questions = {case.question for case in synthetic.CASES}
    for _, scene, indices, question in smoke.WARMUP_SPECS:
        assert question not in test_questions
        if scene is None:
            assert indices == ()
        else:
            assert len(synthetic.scene_frames(scene, indices)) == len(indices)


def test_smoke_entrypoints_and_local_reps_option():
    assert hasattr(smoke.smoke, "remote") and callable(smoke.smoke.remote)
    assert callable(smoke.main)
    params = inspect.signature(smoke.main.info.raw_f).parameters
    assert params["reps"].default == 3
    assert smoke.MAX_REPS == 10
    assert smoke.SCHEMA_VERSION == 1
    assert smoke.SAMPLING["temperature"] == 0.0


def _fake_payload(ok_benchmark: bool = True) -> dict:
    latency = {"n": 3, "mean": 0.25, "median": 0.24, "min": 0.2, "max": 0.3, "stdev": 0.05}
    return {
        "config": {
            "model_id": "org/model",
            "model_revision": "0123456789abcdef",
            "gpu_requested": "L4",
        },
        "environment": {
            "gpu_name": "NVIDIA L4",
            "cuda_version": "12.8",
            "torch_version": "2.11.0",
            "vllm_version": "0.21.0",
            "python_version": "3.12.0",
        },
        "memory_mib": {
            "cuda_before_load": {"total_mib": 23034.0, "free_mib": 22500.0, "used_mib": 534.0},
            "cuda_after_load": {"total_mib": 23034.0, "free_mib": 3000.0, "used_mib": 20034.0},
            "cuda_after_bench": {"total_mib": 23034.0, "free_mib": 3000.0, "used_mib": 20034.0},
            "torch_after_load": {
                "allocated_mib": 8200.0,
                "reserved_mib": 9000.0,
                "peak_allocated_mib": 8200.0,
                "peak_reserved_mib": 9000.0,
            },
            "torch_after_bench": {
                "allocated_mib": 8200.0,
                "reserved_mib": 9000.0,
                "peak_allocated_mib": 8500.0,
                "peak_reserved_mib": 9200.0,
            },
            "nvml": {"available": False, "reason": "pynvml not importable", "samples": 0},
        },
        "timings": {
            "weights_ready_s": 1.5,
            "weights_cache_hit": True,
            "weights_committed": None,
            "weights_commit_error": None,
            "engine_init_s": 40.0,
            "warmup_s": 3.0,
            "tests_wall_s": 12.0,
            "function_wall_s": 56.0,
            "remote_started_epoch_s": 104.0,
            "remote_finished_epoch_s": 160.0,
        },
        "warmups": [
            {
                "name": "text",
                "n_frames": 0,
                "latency_s": 0.1,
                "prompt_tokens": 20,
                "completion_tokens": 2,
                "finish_reason": "stop",
                "raw_answer": "ready",
            }
        ],
        "tests": [
            {
                "case_id": "text_addition",
                "n_frames": 0,
                "expected": "42",
                "runs": [{"ok": True, "latency_s": 0.25}],
                "n_errors": 0,
                "passed": ok_benchmark,
                "consistent": True,
                "distinct_answers": ["42"],
            },
            {
                "case_id": "pickup_first_lift",
                "n_frames": 6,
                "expected": "4",
                "runs": [{"ok": False, "error": {"type": "RuntimeError", "message": "boom"}}],
                "n_errors": 1,
                "passed": False,
                "consistent": False,
                "distinct_answers": [],
            },
        ],
        "benchmarks": {
            "text": {
                "cases": ["text_addition"],
                "n_cases": 1,
                "n_cases_passed": 1 if ok_benchmark else 0,
                "n_runs": 3,
                "n_ok": 3,
                "n_errors": 0,
                "latency_s": latency,
                "time_to_first_token_s": {"n": 3, "mean": 0.1},
                "prompt_tokens": {"n": 3, "mean": 25.0},
                "cached_prompt_tokens": {"n": 3, "mean": 0.0},
                "completion_tokens": {"n": 3, "mean": 1.0},
                "output_tokens_per_second": {"n": 3, "mean": 4.0},
            }
        },
    }


def test_build_result_document_success():
    timing = GpuJobTiming(100.0, 104.0, 160.0, 162.0)
    payload = _fake_payload()
    document, entry = smoke.build_result_document("smoke-test", timing, reps=3, payload=payload)

    assert document["schema_version"] == smoke.SCHEMA_VERSION
    assert document["status"] == "ok"
    assert document["payload"] is payload
    assert document["invocation"]["reps"] == 3
    assert document["invocation"]["client_roundtrip_s"] == pytest.approx(62.0)
    assert entry.kind == "gpu_job"
    assert entry.label == "smoke"
    assert entry.model == smoke.MODEL_ID
    assert entry.gpu == smoke.GPU
    assert entry.usd == pytest.approx(0.01236)
    assert entry.gpu_seconds == pytest.approx(60.0)
    assert entry.meta["status"] == "ok"
    assert entry.meta["tests_total"] == 2
    assert entry.meta["tests_passed"] == 1
    assert entry.meta["tests_ok"] == 1
    assert entry.meta["mean_latency_s"] == {"text": 0.25}
    assert document["cost"]["basis"] == "estimate"
    assert document["cost"]["provider_reported"] is False

    roundtrip = json.loads(json.dumps(to_jsonable(document), allow_nan=False))
    assert roundtrip["entry"]["label"] == "smoke"
    assert roundtrip["cost"]["assumptions"] == list(document["cost"]["assumptions"])


def test_build_result_document_failure_uses_roundtrip_fallback():
    timing = GpuJobTiming(100.0, None, None, 103.0)
    error = {
        "type": "InvalidError",
        "message": "Please add a payment method to use L4 GPU functions.",
    }
    document, entry = smoke.build_result_document(
        "smoke-fail", timing, reps=3, payload=None, error=error
    )
    assert document["status"] == "failed"
    assert document["error"] == error
    assert "payload" not in document
    assert entry.label == "smoke_failed"
    assert entry.gpu_seconds == pytest.approx(3.0)
    assert entry.usd == pytest.approx(0.000618)
    assert entry.meta["error"] == error
    assert document["cost"]["seconds_basis"] == "client_roundtrip_fallback"
    json.dumps(to_jsonable(document), allow_nan=False)


def test_build_result_document_requires_payload_or_error():
    timing = GpuJobTiming(100.0, None, None, 103.0)
    with pytest.raises(ValueError):
        smoke.build_result_document("x", timing, reps=1, payload=None, error=None)
    with pytest.raises(ValueError):
        smoke.build_result_document(
            "x", timing, reps=1, payload=_fake_payload(), error={"type": "A", "message": "b"}
        )


def _patch_local_run(monkeypatch, tmp_path, remote):
    ledger_path = tmp_path / "cost_ledger.jsonl"
    monkeypatch.setattr(smoke.config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(smoke, "CostLedger", lambda: CostLedger(path=ledger_path))
    monkeypatch.setattr(smoke, "smoke", SimpleNamespace(remote=remote))
    return ledger_path


def test_local_entrypoint_failure_path_writes_error_file_and_ledger(tmp_path, monkeypatch, capsys):
    def fail(reps: int = 3):
        raise RuntimeError("Please add a payment method to use L4 GPU functions.")

    ledger_path = _patch_local_run(monkeypatch, tmp_path, fail)
    with pytest.raises(SystemExit) as excinfo:
        smoke.main.info.raw_f(reps=2)
    assert excinfo.value.code == 1

    error_files = list(tmp_path.glob("smoke-*_error.json"))
    assert len(error_files) == 1
    document = json.loads(error_files[0].read_text(encoding="utf-8"))
    assert document["status"] == "failed"
    assert document["error"] == {
        "type": "RuntimeError",
        "message": "Please add a payment method to use L4 GPU functions.",
    }
    assert document["invocation"]["reps"] == 2
    assert document["entry"]["label"] == "smoke_failed"
    entries = CostLedger(path=ledger_path).entries()
    assert len(entries) == 1
    assert entries[0].label == "smoke_failed"
    assert entries[0].gpu == smoke.GPU
    assert entries[0].usd >= 0.0
    out = capsys.readouterr().out
    assert "smoke job failed: RuntimeError: Please add a payment method" in out
    assert "Spent:" in out


def test_local_entrypoint_success_path_writes_result_and_ledger(tmp_path, monkeypatch, capsys):
    payload = _fake_payload()
    ledger_path = _patch_local_run(monkeypatch, tmp_path, lambda reps=3: payload)
    smoke.main.info.raw_f(reps=3)

    result_files = list(tmp_path.glob("smoke-*.json"))
    assert len(result_files) == 1 and not result_files[0].name.endswith("_error.json")
    document = json.loads(result_files[0].read_text(encoding="utf-8"))
    assert document["status"] == "ok"
    assert document["payload"] == payload
    assert document["schema_version"] == smoke.SCHEMA_VERSION
    assert document["cost"]["basis"] == "estimate"
    assert document["cost"]["provider_reported"] is False
    assert document["entry"]["label"] == "smoke"
    entries = CostLedger(path=ledger_path).entries()
    assert len(entries) == 1
    assert entries[0].run_id == document["run_id"]
    assert entries[0].usd == document["entry"]["usd"]
    assert entries[0].meta["tests_total"] == 2
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []
    out = capsys.readouterr().out
    assert "PASS  text_addition" in out
    assert "FAIL  pickup_first_lift" in out
    assert "cost (estimate, not provider-reported)" in out
    assert "Spent:" in out


def test_main_rejects_out_of_range_reps(monkeypatch):
    def never_called(reps: int = 3):
        raise AssertionError("remote call must not happen for invalid reps")

    monkeypatch.setattr(smoke, "smoke", SimpleNamespace(remote=never_called))
    for bad in (0, smoke.MAX_REPS + 1):
        with pytest.raises(SystemExit):
            smoke.main.info.raw_f(reps=bad)


def test_print_report_renders_success_and_failure_documents(tmp_path, capsys):
    timing = GpuJobTiming(100.0, 104.0, 160.0, 162.0)
    ledger = CostLedger(path=tmp_path / "ledger.jsonl")
    document, entry = smoke.build_result_document(
        "smoke-test", timing, reps=3, payload=_fake_payload()
    )
    ledger.log(entry)
    path = tmp_path / "result.json"
    smoke.print_report(document, path, ledger)
    out = capsys.readouterr().out
    assert "model      : org/model @ 0123456789ab" in out
    assert "gpu        : requested L4 -> NVIDIA L4" in out
    assert "nvml       : unavailable (pynvml not importable)" in out
    assert "warm-ups (excluded from steady-state statistics)" in out
    assert "PASS  text_addition" in out
    assert "FAIL  pickup_first_lift" in out
    assert "errors=1" in out
    assert "$0.012360" in out
    assert "$0.015450" in out
    assert "assumptions: see cost.assumptions" in out
    assert f"saved         : {path}" in out
    assert "Spent:     $0.0124" in out
