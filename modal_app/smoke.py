"""GPU smoke test and microbenchmark for the pinned Helios VLM.

Run: uv run modal run modal_app/smoke.py --reps 3
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from helios import config
from helios.answers import normalise_answer
from helios.bench import SmokeCase, summarize, summarize_runs, write_json_atomic
from helios.cost import CostEntry, CostLedger, GpuJobTiming, estimate_gpu_job_cost
from modal_app.common import (
    GPU,
    GPU_MEMORY_UTILIZATION,
    LIMIT_MM_PER_PROMPT,
    MAX_MODEL_LEN,
    MAX_NUM_SEQS,
    MODEL_ID,
    MODEL_REVISION,
    VLLM_VERSION,
    VOLUMES,
    app,
    hf_cache,
    vllm_image,
)
from modal_app.synthetic import (
    CASES,
    FRAME_H,
    FRAME_W,
    chat_messages,
    frames_for,
    scene_frames,
)

MIB = 1024**2
SCHEMA_VERSION = 1
SMOKE_SCALEDOWN_SECONDS = 15
SAMPLING = {"temperature": 0.0, "max_tokens": 64, "seed": 0}
WARMUP_SAMPLING = {"temperature": 0.0, "max_tokens": 16, "seed": 0}
CHAT_TEMPLATE_CONTENT_FORMAT = "openai"
MAX_REPS = 10

WARMUP_SPECS: tuple[tuple[str, str | None, tuple[int, ...], str], ...] = (
    ("text", None, (), "Reply with the single word: ready"),
    (
        "single_image",
        "pickup",
        (0,),
        "Is there a person in this image? Answer with only yes or no.",
    ),
    (
        "multi_image",
        "pickup",
        (0, 1, 2),
        "How many of these frames show the bag on the floor? Answer with only a number.",
    ),
)

MEMORY_NOTES: dict[str, str] = {
    "cuda_mem_get_info": "Driver-level device memory from torch.cuda.mem_get_info; includes every process and CUDA context on the GPU.",
    "torch_allocator": "PyTorch caching allocator for this process only: allocated = live tensors, reserved = allocator-held blocks (including cache). Excludes non-torch allocations and any vLLM engine process other than this one.",
    "torch_after_load": "Peak torch counters captured right after vLLM engine init (weights and engine allocations in this process).",
    "torch_after_bench": "Peak torch counters since reset_peak_memory_stats() after load, i.e. during warm-up and timed tests.",
    "nvml_sampling": "Background thread sampling GPU utilization and device memory about every 0.1 s during warm-up and tests; coarse, not per-call.",
}


def utc_from_epoch(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, UTC).isoformat(timespec="seconds")


def _require_cuda(torch: Any) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this container; a GPU was requested but "
            "torch.cuda.is_available() is False"
        )
    if torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA reports available but no devices are visible")
    torch.cuda.set_device(0)


def _cuda_memory_mib(torch: Any) -> dict[str, float]:
    free, total = torch.cuda.mem_get_info(0)
    return {
        "total_mib": round(total / MIB, 1),
        "free_mib": round(free / MIB, 1),
        "used_mib": round((total - free) / MIB, 1),
    }


def _torch_memory_mib(torch: Any) -> dict[str, float]:
    return {
        "allocated_mib": round(torch.cuda.memory_allocated(0) / MIB, 1),
        "reserved_mib": round(torch.cuda.memory_reserved(0) / MIB, 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / MIB, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / MIB, 1),
    }


class _NvmlSampler:
    """Samples GPU utilization and used device memory in a background thread."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.1) -> None:
        self._device_index = device_index
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self._reason: str | None = None
        self._util: list[float] = []
        self._mem_used_mib: list[float] = []

    def start(self) -> None:
        try:
            import pynvml
        except Exception as exc:
            self._reason = f"pynvml not importable: {type(exc).__name__}: {exc}"
            return
        try:
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
        except Exception as exc:
            self._reason = f"NVML init failed: {type(exc).__name__}: {exc}"
            return
        self._nvml = pynvml
        self._thread = threading.Thread(target=self._loop, name="nvml-sampler", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                self._util.append(float(util.gpu))
                self._mem_used_mib.append(float(mem.used) / MIB)
            except Exception as exc:
                self._reason = f"NVML sampling failed: {type(exc).__name__}: {exc}"
                return
            self._stop.wait(self._interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        if self._thread is None:
            return {"available": False, "reason": self._reason or "not started", "samples": 0}
        result: dict[str, Any] = {
            "available": True,
            "interval_s": self._interval_s,
            "samples": len(self._util),
            "gpu_utilization_pct": summarize(self._util, digits=2),
            "memory_used_mib": summarize(self._mem_used_mib, digits=1),
        }
        if self._reason is not None:
            result["error"] = self._reason
        return result


def _run_case(llm: Any, sampling: Any, case: SmokeCase, reps: int) -> dict[str, Any]:
    frames = frames_for(case)
    messages = chat_messages(case.question, frames)
    runs: list[dict[str, Any]] = []
    for rep in range(reps):
        started = time.perf_counter()
        try:
            outputs = llm.chat(
                messages,
                sampling,
                use_tqdm=False,
                chat_template_content_format=CHAT_TEMPLATE_CONTENT_FORMAT,
            )
            latency_s = time.perf_counter() - started
            request_output = outputs[0]
            completion = request_output.outputs[0]
            raw_answer = completion.text
            prompt_tokens = len(getattr(request_output, "prompt_token_ids", None) or [])
            completion_tokens = len(completion.token_ids)
            metrics = getattr(request_output, "metrics", None)
            first_token_latency = getattr(metrics, "first_token_latency", None)
            finish_reason = completion.finish_reason
            truncated = finish_reason == "length"
            run = {
                "rep": rep,
                "ok": True,
                "latency_s": round(latency_s, 4),
                "time_to_first_token_s": (
                    round(float(first_token_latency), 4)
                    if first_token_latency is not None and first_token_latency > 0
                    else None
                ),
                "prompt_tokens": prompt_tokens,
                "cached_prompt_tokens": getattr(request_output, "num_cached_tokens", None),
                "completion_tokens": completion_tokens,
                "output_tokens_per_second": (
                    round(completion_tokens / latency_s, 3) if latency_s > 0 else None
                ),
                "finish_reason": finish_reason,
                "truncated": truncated,
                "raw_answer": raw_answer,
                "normalised_answer": normalise_answer(raw_answer),
                "valid": (not truncated) and case.validate(raw_answer),
            }
        except Exception as exc:
            run = {
                "rep": rep,
                "ok": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
                "valid": False,
            }
        runs.append(run)

    ok_runs = [run for run in runs if run["ok"]]
    valid_runs = [run for run in ok_runs if run["valid"]]
    distinct_answers = sorted({run["normalised_answer"] for run in ok_runs})
    return {
        "case_id": case.case_id,
        "description": case.description,
        "category": case.category,
        "scene": case.scene,
        "frame_indices": list(case.frame_indices),
        "n_frames": len(frames),
        "question": case.question,
        "expected": case.expected,
        "answer_type": case.answer_type,
        "options": list(case.options),
        "runs": runs,
        "n_runs": len(runs),
        "n_ok": len(ok_runs),
        "n_valid": len(valid_runs),
        "n_errors": len(runs) - len(ok_runs),
        "n_incorrect": sum(1 for run in ok_runs if not run["valid"]),
        "n_truncated": sum(1 for run in ok_runs if run["truncated"]),
        "passed": len(valid_runs) == reps,
        "consistent": len(ok_runs) > 0 and len(distinct_answers) == 1,
        "distinct_answers": distinct_answers,
    }


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes=VOLUMES,
    timeout=30 * 60,
    max_containers=1,
    scaledown_window=SMOKE_SCALEDOWN_SECONDS,
)
def smoke(reps: int = 3) -> dict[str, Any]:
    if not 1 <= reps <= MAX_REPS:
        raise ValueError(f"reps must be between 1 and {MAX_REPS}, got {reps}")

    fn_started_epoch = time.time()
    fn_started = time.perf_counter()

    import platform

    import torch
    import vllm
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    _require_cuda(torch)
    environment = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": ".".join(str(part) for part in torch.cuda.get_device_capability(0)),
        "cuda_available": True,
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "vllm_version": vllm.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    memory: dict[str, Any] = {"cuda_before_load": _cuda_memory_mib(torch)}

    weights_started = time.perf_counter()
    weights_cache_hit = True
    try:
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    except Exception:
        weights_cache_hit = False
        snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    weights_ready_s = time.perf_counter() - weights_started
    weights_committed: bool | None = None
    weights_commit_error: str | None = None
    if not weights_cache_hit:
        weights_committed = False
        try:
            hf_cache.commit()
            weights_committed = True
        except Exception as exc:
            weights_commit_error = f"{type(exc).__name__}: {exc}"

    engine_started = time.perf_counter()
    try:
        llm = LLM(
            model=MODEL_ID,
            revision=MODEL_REVISION,
            max_model_len=MAX_MODEL_LEN,
            max_num_seqs=MAX_NUM_SEQS,
            limit_mm_per_prompt=LIMIT_MM_PER_PROMPT,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            enforce_eager=True,
            disable_log_stats=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"vLLM failed to initialise {MODEL_ID}@{MODEL_REVISION[:12]} on "
            f"{environment['gpu_name']}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        ) from None
    engine_init_s = time.perf_counter() - engine_started
    memory["cuda_after_load"] = _cuda_memory_mib(torch)
    memory["torch_after_load"] = _torch_memory_mib(torch)
    torch.cuda.reset_peak_memory_stats(0)

    sampler = _NvmlSampler()
    sampler.start()

    warmup_sp = SamplingParams(**WARMUP_SAMPLING)
    warmups: list[dict[str, Any]] = []
    warmup_started = time.perf_counter()
    for name, scene, indices, question in WARMUP_SPECS:
        frames = scene_frames(scene, indices) if scene is not None else []
        messages = chat_messages(question, frames)
        started = time.perf_counter()
        try:
            outputs = llm.chat(
                messages,
                warmup_sp,
                use_tqdm=False,
                chat_template_content_format=CHAT_TEMPLATE_CONTENT_FORMAT,
            )
        except Exception as exc:
            raise RuntimeError(
                f"warm-up {name!r} failed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            ) from None
        request_output = outputs[0]
        warmups.append(
            {
                "name": name,
                "n_frames": len(frames),
                "latency_s": round(time.perf_counter() - started, 4),
                "prompt_tokens": len(getattr(request_output, "prompt_token_ids", None) or []),
                "completion_tokens": len(request_output.outputs[0].token_ids),
                "finish_reason": request_output.outputs[0].finish_reason,
                "raw_answer": request_output.outputs[0].text,
            }
        )
    warmup_s = time.perf_counter() - warmup_started

    sampling = SamplingParams(**SAMPLING)
    tests_started = time.perf_counter()
    tests = [_run_case(llm, sampling, case, reps) for case in CASES]
    tests_wall_s = time.perf_counter() - tests_started

    nvml = sampler.stop()
    memory["cuda_after_bench"] = _cuda_memory_mib(torch)
    memory["torch_after_bench"] = _torch_memory_mib(torch)
    memory["nvml"] = nvml
    memory["notes"] = MEMORY_NOTES

    benchmarks: dict[str, Any] = {}
    for category in dict.fromkeys(case.category for case in CASES):
        in_category = [test for test in tests if test["category"] == category]
        category_runs = [run for test in in_category for run in test["runs"]]
        summary = summarize_runs(category_runs)
        summary["cases"] = [test["case_id"] for test in in_category]
        summary["n_cases"] = len(in_category)
        summary["n_cases_passed"] = sum(1 for test in in_category if test["passed"])
        benchmarks[category] = summary

    fn_finished_epoch = time.time()
    return {
        "schema_version": SCHEMA_VERSION,
        "config": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "vllm_version_requested": VLLM_VERSION,
            "gpu_requested": GPU,
            "max_model_len": MAX_MODEL_LEN,
            "max_num_seqs": MAX_NUM_SEQS,
            "limit_mm_per_prompt": dict(LIMIT_MM_PER_PROMPT),
            "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
            "enforce_eager": True,
            "disable_log_stats": False,
            "sampling": dict(SAMPLING),
            "warmup_sampling": dict(WARMUP_SAMPLING),
            "reps": reps,
            "chat_template_content_format": CHAT_TEMPLATE_CONTENT_FORMAT,
            "frame_width": FRAME_W,
            "frame_height": FRAME_H,
            "scaledown_window_s": SMOKE_SCALEDOWN_SECONDS,
        },
        "environment": environment,
        "memory_mib": memory,
        "timings": {
            "weights_ready_s": round(weights_ready_s, 3),
            "weights_cache_hit": weights_cache_hit,
            "weights_committed": weights_committed,
            "weights_commit_error": weights_commit_error,
            "engine_init_s": round(engine_init_s, 3),
            "warmup_s": round(warmup_s, 3),
            "tests_wall_s": round(tests_wall_s, 3),
            "function_wall_s": round(time.perf_counter() - fn_started, 3),
            "remote_started_epoch_s": fn_started_epoch,
            "remote_finished_epoch_s": fn_finished_epoch,
            "remote_started_utc": utc_from_epoch(fn_started_epoch),
            "remote_finished_utc": utc_from_epoch(fn_finished_epoch),
        },
        "warmups": warmups,
        "tests": tests,
        "benchmarks": benchmarks,
    }


def build_result_document(
    run_id: str,
    timing: GpuJobTiming,
    *,
    reps: int,
    payload: dict[str, Any] | None,
    error: dict[str, str] | None = None,
) -> tuple[dict[str, Any], CostEntry]:
    """Assemble the saved result document and ledger entry for a successful or failed job."""
    if (payload is None) == (error is None):
        raise ValueError("provide exactly one of payload or error")
    cost = estimate_gpu_job_cost(timing, GPU, scaledown_window_s=SMOKE_SCALEDOWN_SECONDS)
    successful = payload is not None
    meta: dict[str, Any] = {
        "model_revision": MODEL_REVISION,
        "reps": reps,
        "status": "ok" if successful else "failed",
        "cost_estimate": cost,
    }
    if payload is not None:
        tests = payload["tests"]
        meta["tests_passed"] = sum(1 for test in tests if test["passed"])
        meta["tests_total"] = len(tests)
        meta["tests_ok"] = sum(1 for test in tests if test["n_errors"] == 0)
        meta["mean_latency_s"] = {
            category: summary["latency_s"]["mean"]
            for category, summary in payload["benchmarks"].items()
        }
    else:
        meta["error"] = error
    entry = CostEntry(
        ts=utc_from_epoch(timing.spawned_epoch_s),
        run_id=run_id,
        kind="gpu_job",
        label="smoke" if successful else "smoke_failed",
        usd=cost["estimated_usd"],
        gpu_seconds=cost["estimated_billable_gpu_seconds"],
        gpu=GPU,
        wall_seconds=round(timing.client_roundtrip_s, 2),
        model=MODEL_ID,
        meta=meta,
    )
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "status": "ok" if successful else "failed",
        "invocation": {
            "spawned_utc": utc_from_epoch(timing.spawned_epoch_s),
            "returned_utc": utc_from_epoch(timing.returned_epoch_s),
            "spawned_epoch_s": round(timing.spawned_epoch_s, 3),
            "returned_epoch_s": round(timing.returned_epoch_s, 3),
            "client_roundtrip_s": round(timing.client_roundtrip_s, 3),
            "reps": reps,
        },
        "cost": cost,
        "entry": entry,
    }
    if payload is not None:
        document["payload"] = payload
    else:
        document["error"] = error
        document["note"] = (
            "Remote timings are unavailable; the cost entry is a conservative upper-bound estimate "
            "that assumes the container ran for the whole client round trip."
        )
    return document, entry


def _fmt(value: Any, spec: str = ".2f") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(value, spec)
    return str(value)


def print_report(document: dict[str, Any], path: Path, ledger: CostLedger) -> None:
    payload = document["payload"]
    cost = document["cost"]
    timings = payload["timings"]
    env = payload["environment"]
    mem = payload["memory_mib"]
    cfg = payload["config"]
    before = mem["cuda_before_load"]
    after = mem["cuda_after_load"]
    after_bench = mem["cuda_after_bench"]
    torch_load = mem["torch_after_load"]
    torch_bench = mem["torch_after_bench"]

    print()
    print(f"model      : {cfg['model_id']} @ {cfg['model_revision'][:12]}")
    print(
        f"gpu        : requested {cfg['gpu_requested']} -> {env['gpu_name']} "
        f"(CUDA {env['cuda_version']}, torch {env['torch_version']}, "
        f"vLLM {env['vllm_version']}, Python {env['python_version']})"
    )
    print(
        f"gpu memory : driver total {_fmt(before['total_mib'], '.0f')} MiB | free before load "
        f"{_fmt(before['free_mib'], '.0f')} | after load {_fmt(after['free_mib'], '.0f')} | "
        f"after tests {_fmt(after_bench['free_mib'], '.0f')} MiB"
    )
    print(
        f"torch alloc: after load {_fmt(torch_load['allocated_mib'], '.0f')} alloc / "
        f"{_fmt(torch_load['reserved_mib'], '.0f')} reserved (peak "
        f"{_fmt(torch_load['peak_allocated_mib'], '.0f')} / "
        f"{_fmt(torch_load['peak_reserved_mib'], '.0f')}); during warm-up+tests peak "
        f"{_fmt(torch_bench['peak_allocated_mib'], '.0f')} / "
        f"{_fmt(torch_bench['peak_reserved_mib'], '.0f')} MiB"
    )
    nvml = mem["nvml"]
    if nvml["available"]:
        util = nvml["gpu_utilization_pct"]
        used = nvml["memory_used_mib"]
        print(
            f"nvml       : {nvml['samples']} samples | util mean {_fmt(util['mean'], '.1f')}% "
            f"max {_fmt(util['max'], '.1f')}% | device mem used mean "
            f"{_fmt(used['mean'], '.0f')} MiB"
        )
    else:
        print(f"nvml       : unavailable ({nvml['reason']})")
    weights = "cache hit" if timings["weights_cache_hit"] else "downloaded from Hub"
    print(
        f"timings    : weights {timings['weights_ready_s']:.2f} s ({weights}), engine init "
        f"{timings['engine_init_s']:.2f} s, warm-ups {timings['warmup_s']:.2f} s, tests "
        f"{timings['tests_wall_s']:.2f} s, function wall {timings['function_wall_s']:.2f} s"
    )
    if timings["weights_commit_error"]:
        print(f"warning    : volume commit failed: {timings['weights_commit_error']}")

    print()
    print("warm-ups (excluded from steady-state statistics)")
    print(
        f"  {'name':<14} {'frames':>6} {'latency_s':>10} {'prompt_tok':>10} {'comp_tok':>8}  finish"
    )
    for warmup in payload["warmups"]:
        print(
            f"  {warmup['name']:<14} {warmup['n_frames']:>6} {warmup['latency_s']:>10.2f} "
            f"{warmup['prompt_tokens']:>10} {warmup['completion_tokens']:>8}  "
            f"{warmup['finish_reason']}"
        )

    print()
    print("benchmarks (successful runs only; warm-ups excluded)")
    print(
        f"  {'category':<13} {'cases':>5} {'runs':>5} {'err':>4} {'mean_s':>8} {'median_s':>9} "
        f"{'min_s':>8} {'max_s':>8} {'stdev_s':>8} {'ttft_s':>8} {'prompt_tok':>10} "
        f"{'cached_tok':>10} {'comp_tok':>8} {'out_tok/s':>9}"
    )
    for category, summary in payload["benchmarks"].items():
        latency = summary["latency_s"]
        ttft = summary["time_to_first_token_s"]
        print(
            f"  {category:<13} {summary['n_cases']:>5} {summary['n_runs']:>5} "
            f"{summary['n_errors']:>4} {_fmt(latency['mean'], '.4f'):>8} "
            f"{_fmt(latency['median'], '.4f'):>9} {_fmt(latency['min'], '.4f'):>8} "
            f"{_fmt(latency['max'], '.4f'):>8} {_fmt(latency['stdev'], '.4f'):>8} "
            f"{_fmt(ttft['mean'], '.4f'):>8} {_fmt(summary['prompt_tokens']['mean'], '.1f'):>10} "
            f"{_fmt(summary['cached_prompt_tokens']['mean'], '.1f'):>10} "
            f"{_fmt(summary['completion_tokens']['mean'], '.1f'):>8} "
            f"{_fmt(summary['output_tokens_per_second']['mean'], '.1f'):>9}"
        )

    print()
    print("tests")
    for test in payload["tests"]:
        ok_runs = [run for run in test["runs"] if run["ok"]]
        seen = " | ".join(test["distinct_answers"]) or "-"
        if len(seen) > 40:
            seen = seen[:37] + "..."
        status = "PASS" if test["passed"] else "FAIL"
        mean_latency = summarize(run["latency_s"] for run in ok_runs)["mean"]
        print(
            f"  {status}  {test['case_id']:<20} frames={test['n_frames']} "
            f"expected={test['expected']:<8} seen={seen:<40} errors={test['n_errors']} "
            f"mean={_fmt(mean_latency, '.4f')} s consistent={test['consistent']}"
        )

    print()
    print("cost (estimate, not provider-reported)")
    print(
        f"  point       : {cost['estimated_billable_gpu_seconds']:.2f} s -> "
        f"${cost['estimated_usd']:.6f} at ${cost['usd_per_gpu_hour']:.4f}/GPU-hr"
    )
    print(
        f"                queue+startup {cost['timing']['queue_and_startup_s']:.2f} s + container "
        f"work {cost['timing']['container_work_s']:.2f} s; client round trip "
        f"{cost['timing']['client_roundtrip_s']:.2f} s ({cost['seconds_basis']})"
    )
    print(
        f"  upper bound : {cost['upper_bound_gpu_seconds']:.2f} s -> "
        f"${cost['upper_bound_usd']:.6f} (adds {cost['scaledown_window_s']:.1f} s scaledown window)"
    )
    print("                assumptions: see cost.assumptions in the result JSON")
    print(f"saved         : {path}")
    print(
        "reconcile     : uv run modal billing report --for today --resolution h --show-resources --json"
    )
    print()
    print(ledger.summary())


@app.local_entrypoint()
def main(reps: int = 3) -> None:
    if not 1 <= reps <= MAX_REPS:
        raise SystemExit(f"reps must be between 1 and {MAX_REPS}, got {reps}")

    spawned_epoch = time.time()
    run_id = "smoke-" + datetime.fromtimestamp(spawned_epoch, UTC).strftime("%Y%m%dT%H%M%SZ")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{run_id}] launching Modal smoke job on {GPU} (reps={reps}) ...")

    ledger = CostLedger()
    try:
        payload = smoke.remote(reps=reps)
    except Exception as exc:
        returned_epoch = time.time()
        timing = GpuJobTiming(spawned_epoch, None, None, returned_epoch)
        error = {"type": type(exc).__name__, "message": str(exc)}
        document, entry = build_result_document(
            run_id, timing, reps=reps, payload=None, error=error
        )
        ledger.log(entry)
        error_path = config.RESULTS_DIR / f"{run_id}_error.json"
        write_json_atomic(error_path, document)
        print(f"smoke job failed: {error['type']}: {error['message']}")
        print(
            "cost estimate : "
            f"${entry.usd:.6f} (conservative upper bound over the {timing.client_roundtrip_s:.2f} s "
            "client round trip; no remote timings)"
        )
        print(f"saved         : {error_path}")
        print()
        print(ledger.summary())
        raise SystemExit(1) from None

    returned_epoch = time.time()
    timing = GpuJobTiming(
        spawned_epoch_s=spawned_epoch,
        remote_started_epoch_s=payload["timings"]["remote_started_epoch_s"],
        remote_finished_epoch_s=payload["timings"]["remote_finished_epoch_s"],
        returned_epoch_s=returned_epoch,
    )
    document, entry = build_result_document(run_id, timing, reps=reps, payload=payload)
    ledger.log(entry)
    out_path = config.RESULTS_DIR / f"{run_id}.json"
    write_json_atomic(out_path, document)
    print_report(document, out_path, ledger)
