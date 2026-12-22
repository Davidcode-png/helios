from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from helios.bench import SmokeCase, summarize, summarize_runs, to_jsonable, write_json_atomic


def test_summarize_basic():
    assert summarize([1.0, 2.0, 3.0, 4.0]) == {
        "n": 4,
        "mean": 2.5,
        "median": 2.5,
        "min": 1.0,
        "max": 4.0,
        "stdev": 1.291,
    }


def test_summarize_ignores_none_and_handles_small_inputs():
    assert summarize([]) == {
        "n": 0,
        "mean": None,
        "median": None,
        "min": None,
        "max": None,
        "stdev": None,
    }
    assert summarize([None, None])["n"] == 0
    single = summarize([None, 2.5, None])
    assert single == {"n": 1, "mean": 2.5, "median": 2.5, "min": 2.5, "max": 2.5, "stdev": 0.0}
    assert summarize([1, 2, 3], digits=2) == {
        "n": 3,
        "mean": 2.0,
        "median": 2.0,
        "min": 1.0,
        "max": 3.0,
        "stdev": 1.0,
    }
    assert summarize([1.0, 2.0])["stdev"] == 0.7071


def _run(**overrides):
    base = {
        "ok": True,
        "latency_s": 1.0,
        "time_to_first_token_s": 0.5,
        "prompt_tokens": 100,
        "cached_prompt_tokens": 0,
        "completion_tokens": 5,
        "output_tokens_per_second": 5.0,
    }
    base.update(overrides)
    return base


def test_summarize_runs_uses_only_successful_runs():
    runs = [
        _run(latency_s=1.0, time_to_first_token_s=0.4, output_tokens_per_second=5.0),
        _run(latency_s=3.0, time_to_first_token_s=None, output_tokens_per_second=1.6667),
        {"ok": False, "error": {"type": "RuntimeError", "message": "boom"}},
    ]
    summary = summarize_runs(runs)
    assert summary["n_runs"] == 3
    assert summary["n_ok"] == 2
    assert summary["n_errors"] == 1
    assert summary["latency_s"] == {
        "n": 2,
        "mean": 2.0,
        "median": 2.0,
        "min": 1.0,
        "max": 3.0,
        "stdev": 1.4142,
    }
    assert summary["time_to_first_token_s"] == {
        "n": 1,
        "mean": 0.4,
        "median": 0.4,
        "min": 0.4,
        "max": 0.4,
        "stdev": 0.0,
    }
    assert summary["prompt_tokens"]["mean"] == 100.0
    assert summary["cached_prompt_tokens"]["max"] == 0.0
    assert summary["completion_tokens"]["n"] == 2
    assert summary["output_tokens_per_second"]["max"] == 5.0


def test_summarize_runs_all_errors():
    summary = summarize_runs([{"ok": False}])
    assert summary["n_runs"] == 1
    assert summary["n_ok"] == 0
    assert summary["n_errors"] == 1
    assert summary["latency_s"]["n"] == 0
    assert summary["latency_s"]["mean"] is None


def test_smoke_case_dispatches_validators():
    int_case = SmokeCase("i", "d", "multi_image", "pickup", (0, 1), "q", "4", "integer")
    assert int_case.validate("Frame 4")
    assert not int_case.validate("5")
    yn_case = SmokeCase("y", "d", "single_image", "pickup", (0,), "q", "no", "yes_no")
    assert yn_case.validate("No.")
    assert not yn_case.validate("yes")
    choice_case = SmokeCase(
        "c", "d", "multi_image", "pickup", (0, 1), "q", "carried", "choice", ("floor", "carried")
    )
    assert choice_case.validate("carried")
    assert not choice_case.validate("floor")


def test_smoke_case_rejects_unknown_answer_type():
    case = SmokeCase("b", "d", "text", None, (), "q", "4", "integer")
    object.__setattr__(case, "answer_type", "bogus")
    with pytest.raises(ValueError, match="bogus"):
        case.validate("4")


def test_to_jsonable_handles_dataclasses_paths_containers_and_non_finite():
    @dataclass(frozen=True)
    class Thing:
        a: tuple[int, ...]
        b: Path
        c: float
        d: float
        e: set[str]

    value = {
        "thing": Thing((1, 2), Path("x/y.json"), float("nan"), float("inf"), {"b", "a"}),
        "list": [1, (2, 3)],
        "keys": {1: Path("p")},
        "ok": True,
        "none": None,
    }
    out = to_jsonable(value)
    assert out == {
        "thing": {
            "a": [1, 2],
            "b": str(Path("x/y.json")),
            "c": None,
            "d": None,
            "e": ["a", "b"],
        },
        "list": [1, [2, 3]],
        "keys": {"1": "p"},
        "ok": True,
        "none": None,
    }
    json.dumps(out, allow_nan=False)


def test_to_jsonable_rejects_unsupported_types():
    with pytest.raises(TypeError, match="object"):
        to_jsonable(object())


def test_write_json_atomic_writes_replaces_and_leaves_no_temp_files(tmp_path):
    path = tmp_path / "nested" / "out.json"
    write_json_atomic(path, {"b": 1, "a": [1, (2, 3)], "nan": float("nan")})
    assert path.read_text(encoding="utf-8").endswith("\n")
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "b": 1,
        "a": [1, [2, 3]],
        "nan": None,
    }

    write_json_atomic(path, {"a": "replaced"})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": "replaced"}
    assert [entry.name for entry in path.parent.iterdir()] == ["out.json"]


def test_write_json_atomic_failure_keeps_existing_file(tmp_path):
    path = tmp_path / "out.json"
    write_json_atomic(path, {"ok": True})
    with pytest.raises(TypeError):
        write_json_atomic(path, {"bad": object()})
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}
    assert [entry.name for entry in tmp_path.iterdir()] == ["out.json"]
