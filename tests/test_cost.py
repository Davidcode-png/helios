from __future__ import annotations

import json

import pytest

from helios import config
from helios.cost import (
    COST_ESTIMATE_ASSUMPTIONS,
    GEMINI_COST_ASSUMPTIONS,
    ROBOFLOW_COST_ASSUMPTIONS,
    CostEntry,
    CostLedger,
    GpuJobTiming,
    estimate_gpu_job_cost,
    gemini_call_cost,
    gpu_cost_usd,
    main,
    roboflow_vlm_call_cost,
    token_cost_usd,
    utc_now_iso,
)


def test_gpu_cost_l4_per_hour():
    assert gpu_cost_usd("L4", 3600) == pytest.approx(0.000206 * 3600)
    assert gpu_cost_usd("L4", 0) == 0.0


def test_gpu_cost_unknown_gpu_raises():
    with pytest.raises(KeyError, match="L4"):
        gpu_cost_usd("RTX-9990", 10)


def test_gpu_cost_negative_seconds_raises():
    with pytest.raises(ValueError):
        gpu_cost_usd("L4", -1)


def test_token_cost():
    assert token_cost_usd(0.25, 1.00, 1_000_000, 1_000_000) == pytest.approx(1.25)
    assert token_cost_usd(0.25, 1.00, 0, 0) == 0.0


def _entry(**overrides) -> CostEntry:
    base = {
        "ts": utc_now_iso(),
        "run_id": "r1",
        "kind": "gpu_job",
        "label": "smoke",
        "usd": 0.10,
        "gpu_seconds": 485.0,
        "gpu": "L4",
    }
    base.update(overrides)
    return CostEntry(**base)


def test_ledger_roundtrip_and_summaries(tmp_path):
    path = tmp_path / "nested" / "ledger.jsonl"
    ledger = CostLedger(path=path, budget_usd=13.0)
    assert ledger.entries() == []
    assert ledger.total_usd() == 0.0
    assert ledger.remaining_usd() == 13.0

    ledger.log(_entry(usd=0.10))
    ledger.log(_entry(run_id="r2", kind="vlm_call", usd=0.25, cached=False, prompt_tokens=1200))
    ledger.log(_entry(run_id="r2", kind="vlm_call", usd=0.0, cached=True))

    got = ledger.entries()
    assert len(got) == 3
    assert got[1].prompt_tokens == 1200
    assert got[2].cached is True
    assert ledger.total_usd() == pytest.approx(0.35)
    assert ledger.by_kind() == {"gpu_job": pytest.approx(0.10), "vlm_call": pytest.approx(0.25)}
    assert ledger.by_run() == {"r1": pytest.approx(0.10), "r2": pytest.approx(0.25)}
    assert ledger.remaining_usd() == pytest.approx(12.65)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["gpu_job", "vlm_call", "vlm_call"]


def test_ledger_bad_line_is_reported(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"not": "an entry"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad ledger line"):
        CostLedger(path=path).entries()


def test_cli_prints_summary(tmp_path, capsys):
    path = tmp_path / "ledger.jsonl"
    CostLedger(path=path, budget_usd=13.0).log(_entry(usd=0.5))
    main(["--ledger", str(path), "--budget", "13.0", "--tail", "1"])
    out = capsys.readouterr().out
    assert "Spent:     $0.5000" in out
    assert "Remaining: $12.5000" in out
    assert '"label": "smoke"' in out


def test_default_ledger_lives_under_results():
    assert config.COST_LEDGER.parent == config.RESULTS_DIR
    assert config.BUDGET_USD == 13.0


def test_gpu_job_timing_components():
    timing = GpuJobTiming(
        spawned_epoch_s=100.0,
        remote_started_epoch_s=104.0,
        remote_finished_epoch_s=160.0,
        returned_epoch_s=162.0,
    )
    assert timing.has_remote_timestamps
    assert timing.queue_and_startup_s == pytest.approx(4.0)
    assert timing.container_work_s == pytest.approx(56.0)
    assert timing.client_roundtrip_s == pytest.approx(62.0)


def test_gpu_job_timing_clamps_out_of_order_and_missing_timestamps():
    skewed = GpuJobTiming(105.0, 100.0, 99.0, 98.0)
    assert skewed.queue_and_startup_s == 0.0
    assert skewed.container_work_s == 0.0
    assert skewed.client_roundtrip_s == 0.0

    started_only = GpuJobTiming(100.0, 104.0, None, 120.0)
    assert not started_only.has_remote_timestamps
    assert started_only.queue_and_startup_s == pytest.approx(4.0)
    assert started_only.container_work_s == 0.0
    assert started_only.client_roundtrip_s == pytest.approx(20.0)


def test_estimate_gpu_job_cost_point_and_upper_bound():
    timing = GpuJobTiming(100.0, 104.0, 160.0, 162.0)
    cost = estimate_gpu_job_cost(timing, "L4", scaledown_window_s=15.0)

    assert cost["basis"] == "estimate"
    assert cost["provider_reported"] is False
    assert cost["gpu"] == "L4"
    assert cost["usd_per_gpu_hour"] == pytest.approx(0.7416)
    assert cost["seconds_basis"] == "queue_and_startup_plus_container_work"
    assert cost["timing"]["queue_and_startup_s"] == pytest.approx(4.0)
    assert cost["timing"]["container_work_s"] == pytest.approx(56.0)
    assert cost["timing"]["client_roundtrip_s"] == pytest.approx(62.0)
    assert cost["estimated_billable_gpu_seconds"] == pytest.approx(60.0)
    assert cost["upper_bound_gpu_seconds"] == pytest.approx(75.0)
    assert cost["estimated_usd"] == pytest.approx(60 * 0.000206)
    assert cost["estimated_usd"] == pytest.approx(0.01236)
    assert cost["upper_bound_usd"] == pytest.approx(75 * 0.000206)
    assert cost["upper_bound_usd"] == pytest.approx(0.01545)
    assert cost["assumptions"] == list(COST_ESTIMATE_ASSUMPTIONS)
    assert any("not provider-reported" in line.lower() for line in cost["assumptions"])


def test_estimate_gpu_job_cost_without_scaledown_and_with_fallback():
    timing = GpuJobTiming(100.0, 104.0, 160.0, 162.0)
    cost = estimate_gpu_job_cost(timing, "L4")
    assert cost["upper_bound_gpu_seconds"] == pytest.approx(cost["estimated_billable_gpu_seconds"])
    assert cost["scaledown_window_s"] == 0.0

    failed = GpuJobTiming(100.0, None, None, 110.0)
    fallback = estimate_gpu_job_cost(failed, "L4")
    assert fallback["seconds_basis"] == "client_roundtrip_fallback"
    assert fallback["timing"]["remote_started_epoch_s"] is None
    assert fallback["timing"]["remote_finished_epoch_s"] is None
    assert fallback["estimated_billable_gpu_seconds"] == pytest.approx(10.0)
    assert fallback["estimated_usd"] == pytest.approx(0.00206)


def test_estimate_gpu_job_cost_uses_other_gpu_rates():
    timing = GpuJobTiming(0.0, 0.0, 100.0, 100.0)
    cost = estimate_gpu_job_cost(timing, "H100")
    assert cost["usd_per_gpu_hour"] == pytest.approx(4.2912)
    assert cost["estimated_usd"] == pytest.approx(0.1192)


def test_roboflow_vlm_call_cost_prefers_header_then_body_then_wall():
    header = roboflow_vlm_call_cost(processing_time_s=0.4, provider_time_s=0.25, wall_seconds=1.2)
    assert header["basis"] == "estimate"
    assert header["provider_reported_timing"] is True
    assert header["seconds_basis"] == "x-processing-time_header"
    assert header["execution_seconds"] == pytest.approx(0.4)
    assert header["credits"] == pytest.approx(0.4 / 500)
    assert header["estimated_usd"] == pytest.approx(0.4 / 500 * 4.0)
    assert header["usd_per_credit"] == 4.0
    assert header["execution_seconds_per_credit"] == 500.0
    assert header["wall_seconds"] == 1.2
    assert header["assumptions"] == list(ROBOFLOW_COST_ASSUMPTIONS)

    body = roboflow_vlm_call_cost(processing_time_s=None, provider_time_s=0.25, wall_seconds=1.2)
    assert body["provider_reported_timing"] is True
    assert body["seconds_basis"] == "response_body_time"
    assert body["execution_seconds"] == pytest.approx(0.25)
    assert body["credits"] == pytest.approx(0.0005)
    assert body["estimated_usd"] == pytest.approx(0.002)

    fallback = roboflow_vlm_call_cost(
        processing_time_s=None, provider_time_s=None, wall_seconds=2.0
    )
    assert fallback["provider_reported_timing"] is False
    assert fallback["seconds_basis"] == "wall_time_fallback"
    assert fallback["execution_seconds"] == pytest.approx(2.0)
    assert fallback["credits"] == pytest.approx(0.004)
    assert fallback["estimated_usd"] == pytest.approx(0.016)


def test_roboflow_vlm_call_cost_rejects_bad_inputs():
    with pytest.raises(ValueError):
        roboflow_vlm_call_cost(processing_time_s=-0.1, provider_time_s=None, wall_seconds=1.0)
    with pytest.raises(ValueError):
        roboflow_vlm_call_cost(
            processing_time_s=None, provider_time_s=float("nan"), wall_seconds=1.0
        )
    with pytest.raises(ValueError):
        roboflow_vlm_call_cost(processing_time_s=None, provider_time_s=None, wall_seconds=-1.0)


def test_roboflow_constants_match_documented_pricing():
    assert config.ROBOFLOW_CREDITS_PER_EXECUTION_SECOND == pytest.approx(0.002)
    assert config.ROBOFLOW_EXECUTION_SECONDS_PER_CREDIT == 500.0
    assert config.ROBOFLOW_CREDIT_USD == 4.0
    assert config.ROBOFLOW_FREE_CREDITS_PER_MONTH == 10.0
    assert config.ROBOFLOW_VLM_MODEL == "qwen3vl-2b-instruct"


def test_gemini_constants_match_documented_pricing():
    assert config.GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert config.GEMINI_THINKING_LEVEL == "minimal"
    assert config.GEMINI_PRICING_USD_PER_MILLION["gemini-3.5-flash-lite"] == (0.30, 2.50)
    assert config.GEMINI_PRICING_USD_PER_MILLION["gemini-3.1-flash-lite"] == (0.25, 1.50)
    assert "gemini-3.5-flash-lite" in config.GEMINI_FREE_TIER_MODELS


def test_gemini_call_cost_bills_thinking_tokens_as_output():
    cost = gemini_call_cost(
        model="gemini-3.5-flash-lite",
        prompt_tokens=1_000_000,
        candidate_tokens=400_000,
        thought_tokens=600_000,
    )
    assert cost["basis"] == "estimate"
    assert cost["pricing"] == "paid_tier_list"
    assert cost["model"] == "gemini-3.5-flash-lite"
    assert cost["prompt_tokens"] == 1_000_000
    assert cost["candidate_tokens"] == 400_000
    assert cost["thought_tokens"] == 600_000
    assert cost["completion_tokens"] == 1_000_000
    assert cost["input_usd_per_million"] == 0.30
    assert cost["output_usd_per_million"] == 2.50
    assert cost["free_tier_eligible"] is True
    assert cost["estimated_usd"] == pytest.approx(0.30 + 2.50)
    assert cost["assumptions"] == list(GEMINI_COST_ASSUMPTIONS)
    assert any("not provider-reported billing" in line.lower() for line in cost["assumptions"])

    no_thinking = gemini_call_cost(
        model="gemini-3.5-flash-lite", prompt_tokens=14, candidate_tokens=1
    )
    assert no_thinking["thought_tokens"] == 0
    assert no_thinking["completion_tokens"] == 1
    assert no_thinking["estimated_usd"] == pytest.approx(
        (14 * 0.30 + 1 * 2.50) / 1_000_000, abs=1e-6
    )


def test_gemini_call_cost_rejects_unknown_model_and_bad_tokens():
    with pytest.raises(KeyError, match=r"gemini-3\.5-flash-lite"):
        gemini_call_cost(model="gemini-9", prompt_tokens=1, candidate_tokens=1)
    for kwargs in (
        {"prompt_tokens": -1, "candidate_tokens": 0},
        {"prompt_tokens": 0, "candidate_tokens": -1},
        {"prompt_tokens": 0, "candidate_tokens": 0, "thought_tokens": -1},
        {"prompt_tokens": 1.5, "candidate_tokens": 0},
        {"prompt_tokens": True, "candidate_tokens": 0},
    ):
        with pytest.raises(ValueError):
            gemini_call_cost(model="gemini-3.5-flash-lite", **kwargs)


def test_ledger_roboflow_credits_and_summary_line(tmp_path):
    ledger = CostLedger(path=tmp_path / "ledger.jsonl", budget_usd=13.0)
    ledger.log(
        _entry(kind="vlm_call", usd=0.004, meta={"provider": "roboflow_serverless", "credits": 0.5})
    )
    ledger.log(_entry(kind="vlm_call", usd=0.002, meta={"provider": "other", "credits": 2.0}))
    ledger.log(_entry(usd=0.10))
    assert ledger.roboflow_credits() == pytest.approx(0.5)
    summary = ledger.summary()
    assert "Roboflow credits (est.): 0.5000 (free tier includes 10/month)" in summary
    assert "Spent:     $0.1060" in summary

    plain = CostLedger(path=tmp_path / "plain.jsonl")
    plain.log(_entry(usd=0.10))
    assert "Roboflow credits" not in plain.summary()


def test_estimate_gpu_job_cost_rejects_bad_inputs():
    timing = GpuJobTiming(100.0, 104.0, 160.0, 162.0)
    with pytest.raises(ValueError):
        estimate_gpu_job_cost(timing, "L4", scaledown_window_s=-1.0)
    with pytest.raises(ValueError):
        estimate_gpu_job_cost(timing, "L4", scaledown_window_s=float("nan"))
    with pytest.raises(KeyError):
        estimate_gpu_job_cost(timing, "RTX-9990")
    with pytest.raises(ValueError):
        estimate_gpu_job_cost(GpuJobTiming(float("nan"), None, None, 1.0), "L4")
