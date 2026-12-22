from __future__ import annotations

import json

import pytest

from helios import config
from helios.cost import (
    CostEntry,
    CostLedger,
    gpu_cost_usd,
    main,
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
    # 1M prompt tokens at $0.25/M + 1M completion at $1.00/M = $1.25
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

    # Every line must be standalone JSON (append-only, one entry per line).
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
