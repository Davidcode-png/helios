"""Cost accounting for Modal GPU time and hosted-model tokens.

Every paid operation in the project appends one JSON line to
``results/cost_ledger.jsonl``. The ledger is the single source of truth for
how much of the $12-14 budget is left, so no experiment should spend GPU time
without writing an entry here.

CLI:
    uv run helios-cost            # summary of the ledger
    uv run helios-cost --tail 5   # also show the last 5 entries
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from helios import config


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def gpu_cost_usd(gpu: str, gpu_seconds: float) -> float:
    """USD for ``gpu_seconds`` on a Modal ``gpu`` at list price.

    Raises KeyError for unknown GPU types and ValueError for negative time so
    a typo cannot silently log a zero-cost entry.
    """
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
    """Append-only JSONL ledger with simple summaries."""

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

    def summary(self) -> str:
        entries = self.entries()
        lines: list[str] = []
        if not entries:
            lines.append(f"Ledger: {self.path} (empty)")
        else:
            lines.append(f"Ledger: {self.path} ({len(entries)} entries)")
            lines.append("")
            lines.append(f"{'run_id':<28} {'kind':<16} {'usd':>9}")
            for run_id, usd in sorted(self.by_run().items(), key=lambda kv: kv[0]):
                lines.append(f"{run_id:<28} {'(run total)':<16} {usd:>9.4f}")
            lines.append("")
            lines.append("By kind:")
            for kind, usd in sorted(self.by_kind().items()):
                lines.append(f"  {kind:<16} ${usd:.4f}")
        lines.append("")
        lines.append(f"Spent:     ${self.total_usd():.4f}")
        lines.append(f"Budget:    ${self.budget_usd:.2f}")
        lines.append(f"Remaining: ${self.remaining_usd():.4f}")
        return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show the Helios cost ledger.")
    parser.add_argument("--ledger", default=None, help="Path to ledger JSONL (default: config)")
    parser.add_argument("--budget", type=float, default=None, help="Budget in USD (default: config)")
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
