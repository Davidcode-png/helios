"""Cost accounting for Modal GPU time and hosted-model tokens.

Each paid operation appends one JSON line to ``results/cost_ledger.jsonl``.
CLI: ``uv run helios-cost`` (``--tail N`` lists the last N entries).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from helios import config


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def gpu_cost_usd(gpu: str, gpu_seconds: float) -> float:
    """USD for ``gpu_seconds`` on ``gpu`` at Modal list price."""
    if gpu_seconds < 0:
        raise ValueError(f"gpu_seconds must be >= 0, got {gpu_seconds}")
    try:
        rate = config.GPU_USD_PER_SECOND[gpu]
    except KeyError:
        known = ", ".join(sorted(config.GPU_USD_PER_SECOND))
        raise KeyError(f"unknown GPU {gpu!r}; known: {known}") from None
    return rate * gpu_seconds


def token_cost_usd(
    usd_per_million_prompt: float,
    usd_per_million_completion: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """USD for a hosted LLM call (controller LLM). Rates are per 1M tokens."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("token counts must be >= 0")
    return (
        prompt_tokens * usd_per_million_prompt + completion_tokens * usd_per_million_completion
    ) / 1_000_000


COST_ESTIMATE_ASSUMPTIONS: tuple[str, ...] = (
    "Estimate, not provider-reported billing: USD = estimated billable GPU-seconds x Modal list "
    "price for the requested GPU (https://modal.com/pricing, checked 2026-12-22).",
    "Point estimate = (remote start - local spawn) + (remote return - remote start), i.e. queue "
    "wait + container startup + container work. Counting the unobservable queue wait as billable "
    "is a deliberate conservative margin.",
    "Remote container wall time (function body start to return) excludes any container setup Modal "
    "does before the function body runs, and includes weight download/load, engine init, warm-up "
    "and timed calls.",
    "The scaledown window is added only to the upper bound. A one-off `modal run` container is "
    "expected to be torn down at exit; if a tail is billed anyway, the upper bound covers it.",
    "When remote timestamps are missing (failed call), the whole client round trip is used as a "
    "conservative fallback because it is unknown whether the container started.",
    "Modal's billing report is bucketed hourly per workspace object and cannot attribute cost to "
    "one function call; use `uv run modal billing report --for today --resolution h "
    "--show-resources --json` to reconcile manually.",
)


@dataclass(frozen=True)
class GpuJobTiming:
    """Unix-epoch timestamps (seconds) around one remote GPU job."""

    spawned_epoch_s: float
    remote_started_epoch_s: float | None
    remote_finished_epoch_s: float | None
    returned_epoch_s: float

    @property
    def has_remote_timestamps(self) -> bool:
        return self.remote_started_epoch_s is not None and self.remote_finished_epoch_s is not None

    @property
    def queue_and_startup_s(self) -> float:
        if self.remote_started_epoch_s is None:
            return 0.0
        return max(0.0, self.remote_started_epoch_s - self.spawned_epoch_s)

    @property
    def container_work_s(self) -> float:
        if not self.has_remote_timestamps:
            return 0.0
        assert self.remote_started_epoch_s is not None and self.remote_finished_epoch_s is not None
        return max(0.0, self.remote_finished_epoch_s - self.remote_started_epoch_s)

    @property
    def client_roundtrip_s(self) -> float:
        return max(0.0, self.returned_epoch_s - self.spawned_epoch_s)


def _optional_round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def estimate_gpu_job_cost(
    timing: GpuJobTiming, gpu: str, scaledown_window_s: float = 0.0
) -> dict[str, Any]:
    """Conservative cost estimate for one GPU job at Modal list price.

    Assumptions are documented in ``COST_ESTIMATE_ASSUMPTIONS``. Not provider-reported billing.
    """
    if not math.isfinite(scaledown_window_s) or scaledown_window_s < 0:
        raise ValueError(f"scaledown_window_s must be finite and >= 0, got {scaledown_window_s}")
    if not all(
        math.isfinite(value)
        for value in (
            timing.spawned_epoch_s,
            timing.returned_epoch_s,
            *(
                value
                for value in (timing.remote_started_epoch_s, timing.remote_finished_epoch_s)
                if value is not None
            ),
        )
    ):
        raise ValueError("timing timestamps must be finite")
    rate = gpu_cost_usd(gpu, 1.0)
    if timing.has_remote_timestamps:
        estimated_s = timing.queue_and_startup_s + timing.container_work_s
        seconds_basis = "queue_and_startup_plus_container_work"
    else:
        estimated_s = timing.client_roundtrip_s
        seconds_basis = "client_roundtrip_fallback"
    upper_s = estimated_s + scaledown_window_s
    return {
        "basis": "estimate",
        "provider_reported": False,
        "gpu": gpu,
        "usd_per_gpu_second": rate,
        "usd_per_gpu_hour": round(rate * 3600, 4),
        "scaledown_window_s": round(float(scaledown_window_s), 3),
        "seconds_basis": seconds_basis,
        "timing": {
            "spawned_epoch_s": round(timing.spawned_epoch_s, 3),
            "remote_started_epoch_s": _optional_round(timing.remote_started_epoch_s, 3),
            "remote_finished_epoch_s": _optional_round(timing.remote_finished_epoch_s, 3),
            "returned_epoch_s": round(timing.returned_epoch_s, 3),
            "queue_and_startup_s": round(timing.queue_and_startup_s, 3),
            "container_work_s": round(timing.container_work_s, 3),
            "client_roundtrip_s": round(timing.client_roundtrip_s, 3),
        },
        "estimated_billable_gpu_seconds": round(estimated_s, 2),
        "upper_bound_gpu_seconds": round(upper_s, 2),
        "estimated_usd": round(gpu_cost_usd(gpu, estimated_s), 6),
        "upper_bound_usd": round(gpu_cost_usd(gpu, upper_s), 6),
        "assumptions": list(COST_ESTIMATE_ASSUMPTIONS),
    }


ROBOFLOW_COST_ASSUMPTIONS: tuple[str, ...] = (
    "Estimate from provider-reported execution time, not provider-reported billing: Roboflow "
    "Serverless bills hosted VLMs at 1 credit per 500 execution seconds (0.002 credits/s; "
    "https://docs.roboflow.com/deployment/roboflow-cloud/serverless-api/model-pricing, checked "
    "2026-12-22). No per-call minimum is applied; a 0.1 s minimum (used for some per-image "
    "billing) would raise credits by up to 2x for the fastest calls.",
    "Execution seconds come from the x-processing-time response header, falling back to the `time` "
    "field of the response body. Wall time (network, queueing, cold start) is recorded but not "
    "billed. If both provider timings are missing, wall time is used as a labelled upper-bound "
    "fallback.",
    "Credits are valued at $4.00 each, the prepaid list price ('starting at $4'; "
    "https://roboflow.com/pricing, checked 2026-12-22). Free-tier credits cost $0 and include 10 "
    "per month; usd is the replacement value of credits consumed, not a charge.",
    "The serverless API does not return per-call credit usage and the workspace billing usage report "
    "is not available for this workspace; the Roboflow app's usage chart and credit balance are "
    "authoritative. Failed requests (408/429/5xx, transport errors) are not billed and not logged.",
)


def roboflow_vlm_call_cost(
    *,
    processing_time_s: float | None,
    provider_time_s: float | None,
    wall_seconds: float,
) -> dict[str, Any]:
    """Estimate credits and USD for one hosted Roboflow VLM call (assumptions above)."""
    for name, value in (
        ("processing_time_s", processing_time_s),
        ("provider_time_s", provider_time_s),
    ):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and >= 0, got {value}")
    if not math.isfinite(wall_seconds) or wall_seconds < 0:
        raise ValueError(f"wall_seconds must be finite and >= 0, got {wall_seconds}")
    if processing_time_s is not None:
        execution_s, basis, provider_timing = (
            float(processing_time_s),
            "x-processing-time_header",
            True,
        )
    elif provider_time_s is not None:
        execution_s, basis, provider_timing = float(provider_time_s), "response_body_time", True
    else:
        execution_s, basis, provider_timing = float(wall_seconds), "wall_time_fallback", False
    credits = execution_s * config.ROBOFLOW_CREDITS_PER_EXECUTION_SECOND
    return {
        "basis": "estimate",
        "provider_reported_timing": provider_timing,
        "seconds_basis": basis,
        "execution_seconds": round(execution_s, 6),
        "credits": round(credits, 8),
        "usd_per_credit": config.ROBOFLOW_CREDIT_USD,
        "execution_seconds_per_credit": config.ROBOFLOW_EXECUTION_SECONDS_PER_CREDIT,
        "estimated_usd": round(credits * config.ROBOFLOW_CREDIT_USD, 6),
        "wall_seconds": round(float(wall_seconds), 4),
        "assumptions": list(ROBOFLOW_COST_ASSUMPTIONS),
    }


GEMINI_COST_ASSUMPTIONS: tuple[str, ...] = (
    "Estimate, not provider-reported billing: token counts are provider-reported in usageMetadata "
    "(promptTokenCount, candidatesTokenCount, thoughtsTokenCount), priced at Google AI Studio "
    "paid-tier list prices (https://ai.google.dev/gemini-api/docs/pricing, checked 2026-12-22).",
    "Thinking tokens (thoughtsTokenCount) are billed at the output rate, so completion_tokens = "
    "candidatesTokenCount + thoughtsTokenCount.",
    "On the free tier list price is $0; usd is the paid-tier list value of the tokens used, for "
    "budget accounting, not a charge. Free-tier prompts and outputs may be used by Google to "
    "improve its products. Reconcile against Google AI Studio usage/billing reports.",
    "Failed requests (408/429/5xx, transport errors) are not billed and not logged; one "
    "controller_call ledger entry is written per successful call.",
)


def gemini_call_cost(
    *,
    model: str,
    prompt_tokens: int,
    candidate_tokens: int,
    thought_tokens: int = 0,
) -> dict[str, Any]:
    """Estimate USD for one Gemini generateContent call from provider-reported token counts."""
    for name, value in (
        ("prompt_tokens", prompt_tokens),
        ("candidate_tokens", candidate_tokens),
        ("thought_tokens", thought_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    try:
        input_rate, output_rate = config.GEMINI_PRICING_USD_PER_MILLION[model]
    except KeyError:
        known = ", ".join(sorted(config.GEMINI_PRICING_USD_PER_MILLION))
        raise KeyError(f"unknown Gemini model {model!r}; known: {known}") from None
    completion_tokens = candidate_tokens + thought_tokens
    usd = token_cost_usd(input_rate, output_rate, prompt_tokens, completion_tokens)
    return {
        "basis": "estimate",
        "pricing": "paid_tier_list",
        "model": model,
        "input_usd_per_million": input_rate,
        "output_usd_per_million": output_rate,
        "prompt_tokens": prompt_tokens,
        "candidate_tokens": candidate_tokens,
        "thought_tokens": thought_tokens,
        "completion_tokens": completion_tokens,
        "free_tier_eligible": model in config.GEMINI_FREE_TIER_MODELS,
        "estimated_usd": round(usd, 6),
        "assumptions": list(GEMINI_COST_ASSUMPTIONS),
    }


@dataclass(frozen=True)
class CostEntry:
    """One billable operation."""

    ts: str
    run_id: str
    kind: str  # "gpu_job" | "vlm_call" | "controller_call" | ...
    label: str
    usd: float
    gpu_seconds: float = 0.0
    gpu: str | None = None
    wall_seconds: float = 0.0
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class CostLedger:
    """Append-only JSONL ledger."""

    def __init__(self, path: Path | str | None = None, budget_usd: float | None = None):
        self.path = Path(path) if path is not None else config.COST_LEDGER
        self.budget_usd = config.BUDGET_USD if budget_usd is None else float(budget_usd)

    def log(self, entry: CostEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), sort_keys=True) + "\n")

    def entries(self) -> list[CostEntry]:
        if not self.path.exists():
            return []
        out: list[CostEntry] = []
        for i, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(CostEntry(**json.loads(line)))
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{self.path}:{i}: bad ledger line: {exc}") from exc
        return out

    def total_usd(self) -> float:
        return sum(e.usd for e in self.entries())

    def by_kind(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for e in self.entries():
            totals[e.kind] = totals.get(e.kind, 0.0) + e.usd
        return totals

    def by_run(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for e in self.entries():
            totals[e.run_id] = totals.get(e.run_id, 0.0) + e.usd
        return totals

    def remaining_usd(self) -> float:
        return self.budget_usd - self.total_usd()

    def roboflow_credits(self) -> float:
        return sum(
            float(e.meta.get("credits", 0.0))
            for e in self.entries()
            if e.meta.get("provider") == "roboflow_serverless"
        )

    def summary(self) -> str:
        entries = self.entries()
        lines: list[str] = []
        if not entries:
            lines.append(f"Ledger: {self.path} (empty)")
        else:
            lines.append(f"Ledger: {self.path} ({len(entries)} entries)")
            lines.append("")
            by_run = sorted(self.by_run().items(), key=lambda kv: kv[0])
            width = max(28, max(len(run_id) for run_id, _ in by_run) + 2)
            lines.append(f"{'run_id':<{width}} {'kind':<16} {'usd':>9}")
            for run_id, usd in by_run:
                lines.append(f"{run_id:<{width}} {'(run total)':<16} {usd:>9.4f}")
            lines.append("")
            lines.append("By kind:")
            for kind, usd in sorted(self.by_kind().items()):
                lines.append(f"  {kind:<16} ${usd:.4f}")
            credits = self.roboflow_credits()
            if credits > 0:
                lines.append(
                    f"Roboflow credits (est.): {credits:.4f} "
                    f"(free tier includes {config.ROBOFLOW_FREE_CREDITS_PER_MONTH:g}/month)"
                )
        lines.append("")
        lines.append(f"Spent:     ${self.total_usd():.4f}")
        lines.append(f"Budget:    ${self.budget_usd:.2f}")
        lines.append(f"Remaining: ${self.remaining_usd():.4f}")
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show the Helios cost ledger.")
    parser.add_argument("--ledger", default=None, help="Path to ledger JSONL (default: config)")
    parser.add_argument(
        "--budget", type=float, default=None, help="Budget in USD (default: config)"
    )
    parser.add_argument("--tail", type=int, default=0, help="Print the last N entries as JSON")
    args = parser.parse_args(argv)

    ledger = CostLedger(path=args.ledger, budget_usd=args.budget)
    print(ledger.summary())
    if args.tail > 0:
        print("\nLast entries:")
        for e in ledger.entries()[-args.tail :]:
            print(" ", json.dumps(asdict(e), sort_keys=True))


if __name__ == "__main__":
    main()
