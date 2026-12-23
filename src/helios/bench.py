"""Benchmark statistics, smoke-case definitions, and atomic JSON persistence."""

from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal

from helios.answers import validate_choice, validate_integer, validate_yes_no

AnswerType = Literal["integer", "yes_no", "choice", "freeform"]
Category = Literal["text", "single_image", "multi_image"]

RUN_METRICS: tuple[str, ...] = (
    "latency_s",
    "time_to_first_token_s",
    "prompt_tokens",
    "cached_prompt_tokens",
    "completion_tokens",
    "output_tokens_per_second",
)


def summarize(values: Iterable[float | None], *, digits: int = 4) -> dict[str, int | float | None]:
    """Mean, median, min, max and sample stdev over non-None values."""
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "stdev": None}
    return {
        "n": len(numbers),
        "mean": round(statistics.fmean(numbers), digits),
        "median": round(statistics.median(numbers), digits),
        "min": round(min(numbers), digits),
        "max": round(max(numbers), digits),
        "stdev": round(statistics.stdev(numbers), digits) if len(numbers) > 1 else 0.0,
    }


def summarize_runs(runs: Sequence[Mapping[str, Any]], *, digits: int = 4) -> dict[str, Any]:
    """Per-metric summaries over successful runs only, plus run/error counts."""
    ok_runs = [run for run in runs if run.get("ok")]
    summary: dict[str, Any] = {
        "n_runs": len(runs),
        "n_ok": len(ok_runs),
        "n_errors": len(runs) - len(ok_runs),
    }
    for metric in RUN_METRICS:
        summary[metric] = summarize((run.get(metric) for run in ok_runs), digits=digits)
    return summary


@dataclass(frozen=True)
class SmokeCase:
    """One deterministic smoke-test case with its own answer validator."""

    case_id: str
    description: str
    category: Category
    scene: str | None
    frame_indices: tuple[int, ...]
    question: str
    expected: str
    answer_type: AnswerType
    options: tuple[str, ...] = ()

    def validate(self, raw_answer: str) -> bool:
        if self.answer_type == "freeform":
            return True
        if self.answer_type == "integer":
            return validate_integer(raw_answer, int(self.expected))
        if self.answer_type == "yes_no":
            return validate_yes_no(raw_answer, self.expected == "yes")
        if self.answer_type == "choice":
            return validate_choice(raw_answer, self.expected, self.options)
        raise ValueError(f"unknown answer_type {self.answer_type!r}")


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses/containers/paths to plain JSON types; non-finite floats become None."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [to_jsonable(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"value of type {type(value).__name__} is not JSON-serializable")


def _replace_with_retry(source: Path, target: Path, *, attempts: int = 8) -> None:
    """``os.replace`` with short retries; on Windows a concurrent reader briefly locks ``target``."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.01 * (attempt + 1))


def write_json_atomic(path: Path | str, document: Any) -> Path:
    """Serialize ``document`` and move it into place atomically (temp file in the same directory)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(document), indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target
