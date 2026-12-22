# Helios — Autonomous Video Investigation Agent

**Research question:** *Can an autonomous agent improve video question-answering accuracy and
temporal grounding by iteratively selecting and using specialised computer-vision tools — and does
it know when it has enough evidence to stop?*

Working title: *Evidence-Grounded Video Question Answering through Autonomous Tool Selection and
Iterative Temporal Investigation.*

Status: **M0 — scaffold, cost ledger, Modal GPU smoke test / microbenchmark** (nothing else is built yet).

## Constraints this repo is designed around

- **No local GPU.** Laptop is CPU-only; all model inference runs on **Modal** (serverless GPU),
  driven from this repo. Local Python runs the agent loop, evaluation harness and data plumbing.
- **Budget: $12–14 of Modal credit for the whole test project.** Every paid run logs to
  `results/cost_ledger.jsonl`; check it with `uv run helios-cost`.
- **Evaluation first.** Metric harness and baselines are built before the agent (see plan below).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and a logged-in Modal CLI (`modal token new` if needed).

```bash
uv sync                                           # Python 3.11 venv in .venv + project install
uv run pytest                                     # unit tests (no GPU)
uv run modal run modal_app/smoke.py               # GPU smoke test: pinned VLM on one L4 (default 3 reps)
uv run modal run modal_app/smoke.py --reps 5      # same, with 5 timed runs per case (1..10)
uv run helios-cost                                # spend so far vs. budget
uv run modal billing report --for today --resolution h --show-resources --json  # provider-side reconciliation
```

The first GPU run downloads ~7.2 GB of weights into the `helios-hf-cache` Volume (included in the
run's time and cost estimate) and commits the volume; later cold starts read from the cache.
A Modal account needs a payment method on file before any GPU function can even be created.

Deploy the OpenAI-compatible VLM endpoint (scale-to-zero, max one L4) once the smoke test passes:

```bash
uv run modal deploy modal_app/vllm_server.py
```

Stop it when you are not using it (otherwise the container stays warm for 60 s after each request,
and a forgotten `modal serve` keeps billing):

```bash
uv run modal app stop helios
```

## Repo layout

```
Helios/
├── pyproject.toml / uv.lock / .python-version
├── src/helios/
│   ├── config.py          # paths, budget, Modal GPU list prices
│   ├── cost.py            # CostLedger (JSONL), GPU job cost estimate, helios-cost CLI
│   ├── answers.py         # answer normalisation + integer / yes-no / choice validators
│   └── bench.py           # latency statistics, SmokeCase, atomic JSON writer
│   # next: datasets/, video/, tools/, agent/, evaluation/, vlm client
├── modal_app/
│   ├── common.py          # pinned VLM, GPU, volumes, vllm_image
│   ├── synthetic.py       # deterministic synthetic frames, chat messages, smoke cases
│   ├── smoke.py           # GPU smoke test and microbenchmark (modal run)
│   └── vllm_server.py     # OpenAI-compatible vLLM endpoint (modal deploy)
├── tests/                 # pytest suite (no GPU needed)
├── results/               # cost_ledger.jsonl + run artifacts (git-ignored)
├── data/                  # datasets, videos, frames, indexes (git-ignored)
└── configs/
```

## Cost model (Modal, checked 2026-12-22)

| GPU | $/second | $/hour |
| --- | --- | --- |
| L4 (default) | 0.000206 | 0.74 |
| L40S | 0.000553 | 1.99 |
| A100 40GB | 0.000608 | 2.19 |
| H100 | 0.001192 | 4.29 |

Modal bills container load time plus processing time, including the idle tail after the last
input (`SCALEDOWN_SECONDS` in `modal_app/common.py`). Per-call billing is not exposed by Modal
(hourly buckets per workspace object only), so the smoke job records a clearly labelled
**estimate**, never a provider-reported figure. See "Smoke test and microbenchmark" below.

Rules for keeping within $12–14:

1. Scale to zero always (`min_containers` unset); deploy nothing that idles.
2. VLM calls go through the separate vLLM endpoint, never from the same container as the agent
   loop (no paying for GPU while the controller LLM thinks).
3. Push the smoke numbers into the budget: eval-set sizes are chosen from measured
   GPU-seconds/query, not guessed.
4. Cache VLM responses by `(model revision, prompt, frame hashes, sampling params)` once the
   client exists.

## Pinned VLM

| | |
| --- | --- |
| Model | `cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit` |
| Revision | `914bc902ca94c0135be5aa70f25a616bfc853140` |
| Serving | vLLM `0.21.0`, OpenAI-compatible, L4, `max_model_len=8192`, `--enforce-eager` |
| Frame size | 448×256 → 14×8 = 112 visual tokens per frame (patch 16, merge 2); 6 frames ≈ 700 visual tokens |
| Fallback | `Qwen/Qwen2.5-VL-7B-Instruct-AWQ` if the AWQ build misbehaves |

Weights are cached in the Modal Volume `helios-hf-cache` (`/root/.cache/huggingface`) so cold
starts do not re-download 7 GB.

## Smoke test and microbenchmark

`modal_app/smoke.py` runs one short L4 job (`scaledown_window=15 s`, `max_containers=1`) and writes
`results/smoke-<UTC>.json`, one ledger line, and prints a summary. It answers: does the pinned model
load on the configured GPU, can it handle text / single-image / multi-image inputs, what does it
cost in memory and time, and how much did the run cost?

**Timings (all wall-clock, `perf_counter`; warm-ups kept separate):**

| Phase | Where | Notes |
| --- | --- | --- |
| `weights_ready_s` | remote | `snapshot_download(local_files_only=True)`; on a cache miss the Hub download is included and the volume is committed |
| `engine_init_s` | remote | `LLM(...)` construction after weights are on disk (no download in this span) |
| `warmup_s` | remote | one text, one single-image, one multi-image request, excluded from statistics |
| `tests_wall_s` | remote | all timed cases × `reps` |
| `function_wall_s` | remote | function body start to return |
| `queue_and_startup_s` | derived | remote start − local spawn (input dispatch, scheduling, container boot as observed from outside) |
| `client_roundtrip_s` | local | local spawn → remote result returned; includes local/network overhead |

**Per-run and aggregate metrics** (aggregates use successful runs only): latency mean/median/min/max/
sample stdev, time to first token (`RequestOutput.metrics.first_token_latency`, needs
`disable_log_stats=False`), prompt tokens, cached prompt tokens (`num_cached_tokens`), completion
tokens, output tokens/s, `finish_reason`; per case: `n_ok`, `n_errors`, `n_valid`, `n_incorrect`,
`n_truncated`, `passed` (all reps valid), `consistent` (all successful reps normalise to one answer),
`distinct_answers`, raw and normalised answers. `benchmarks` aggregates per category
(`text`, `single_image`, `multi_image`). Warm-ups are reported separately in `warmups`.

**Memory:** `torch.cuda.mem_get_info` (driver-level total/free/used) before load, after load and after
tests; PyTorch allocator current/peak allocated/reserved right after load and peak since a
`reset_peak_memory_stats()` boundary after load (so `torch_after_bench` covers warm-ups + tests);
optional NVML background sampling (~0.1 s) of GPU utilization and device memory. PyTorch allocator
numbers are this process only and are **not** total GPU usage — driver/NVML figures are. When the vLLM
engine runs in a separate process, allocator stats will not include the engine's weights. All of
this is spelled out in `memory_mib.notes` in the JSON.

**Cases** (`modal_app/synthetic.py`, deterministic Pillow frames): text arithmetic; single-image
holding yes/no (lifted frame vs. not-yet-lifted frame); multi-image red-circle counting; pickup
frame index (first lift = 4); temporal ordering (before/after); last-frame state (floor/carried).
Each case has a unique id, description, frame list, expected answer, and a validator
(`helios/answers.py`): integers accept "4", "Frame 4", "The answer is 4." but reject "4 or 5",
"frames 0 to 5", "14", "4.0"; yes/no rejects ambiguous answers containing both; choice accepts an
option word only if no other option word is present. Validation is deterministic — no LLM judge.
`reps` repeated runs of each case also serve as the consistency check.

**Cost estimate** (`estimate_gpu_job_cost` in `helios/cost.py`, assumptions embedded in every JSON):

- point estimate = queue+startup + container work = remote finished − local spawned, at the requested
  GPU's Modal list price (includes the unobservable queue wait as a conservative margin);
- upper bound = point estimate + `scaledown_window_s` (15 s);
- if remote timestamps are missing (call failed) the whole client round trip is used as a fallback;
- the ledger entry stores the point estimate (`usd`, `gpu_seconds`) and the full breakdown in
  `meta.cost_estimate`; a failed call logs `label="smoke_failed"`;
- reconcile against `uv run modal billing report --for today --resolution h --show-resources --json`
  (hourly buckets per workspace object — cannot be attributed to one function call).

Result JSON shape (abridged; the full schema is versioned by `schema_version: 1`):

```json
{
  "schema_version": 1,
  "run_id": "smoke-20261222T210000Z",
  "status": "ok",
  "invocation": {"spawned_utc": "...", "returned_utc": "...", "client_roundtrip_s": 62.0, "reps": 3},
  "cost": {
    "basis": "estimate", "provider_reported": false, "gpu": "L4",
    "usd_per_gpu_hour": 0.7416, "scaledown_window_s": 15.0,
    "seconds_basis": "queue_and_startup_plus_container_work",
    "timing": {"queue_and_startup_s": 4.0, "container_work_s": 56.0, "client_roundtrip_s": 62.0},
    "estimated_billable_gpu_seconds": 60.0, "estimated_usd": 0.01236,
    "upper_bound_gpu_seconds": 75.0, "upper_bound_usd": 0.01545,
    "assumptions": ["Estimate, not provider-reported billing: ..."]
  },
  "entry": {"ts": "...", "run_id": "smoke-...", "kind": "gpu_job", "label": "smoke", "usd": 0.01236,
            "gpu_seconds": 60.0, "gpu": "L4", "wall_seconds": 62.0, "model": "cyankiwi/...", "meta": {}},
  "payload": {
    "schema_version": 1,
    "config": {"model_id": "...", "model_revision": "914bc902...", "vllm_version_requested": "0.21.0",
               "gpu_requested": "L4", "reps": 3, "sampling": {"temperature": 0.0, "max_tokens": 64, "seed": 0}},
    "environment": {"gpu_name": "NVIDIA L4", "cuda_version": "...", "torch_version": "...",
                    "vllm_version": "0.21.0", "python_version": "3.12.x"},
    "memory_mib": {"cuda_before_load": {}, "cuda_after_load": {}, "cuda_after_bench": {},
                   "torch_after_load": {}, "torch_after_bench": {}, "nvml": {}, "notes": {}},
    "timings": {"weights_ready_s": 1.2, "weights_cache_hit": true, "engine_init_s": 45.0,
                "warmup_s": 3.0, "tests_wall_s": 12.0, "function_wall_s": 56.0,
                "remote_started_epoch_s": 1766..., "remote_finished_epoch_s": 1766...},
    "warmups": [{"name": "text", "n_frames": 0, "latency_s": 0.1, "prompt_tokens": 20, "completion_tokens": 2, "finish_reason": "stop", "raw_answer": "ready"}],
    "tests": [{"case_id": "pickup_first_lift", "category": "multi_image", "n_frames": 6, "expected": "4",
               "runs": [{"rep": 0, "ok": true, "latency_s": 1.23, "time_to_first_token_s": 0.45,
                         "prompt_tokens": 745, "cached_prompt_tokens": 0, "completion_tokens": 3,
                         "output_tokens_per_second": 2.44, "finish_reason": "stop", "truncated": false,
                         "raw_answer": "4", "normalised_answer": "4", "valid": true}],
               "n_runs": 3, "n_ok": 3, "n_valid": 3, "n_errors": 0, "passed": true, "consistent": true, "distinct_answers": ["4"]}],
    "benchmarks": {"multi_image": {"n_runs": 12, "n_ok": 12, "n_errors": 0,
                                   "latency_s": {"n": 12, "mean": 1.2, "median": 1.2, "min": 1.1, "max": 1.3, "stdev": 0.06},
                                   "time_to_first_token_s": {}, "prompt_tokens": {}, "cached_prompt_tokens": {},
                                   "completion_tokens": {}, "output_tokens_per_second": {},
                                   "cases": ["count_red_last", "pickup_first_lift", "pickup_before_after", "last_frame_state"],
                                   "n_cases": 4, "n_cases_passed": 4}}
  }
}
```

Values above are illustrative, not measured. A failed call writes `results/smoke-<UTC>_error.json`
(`status: "failed"`, error type/message, roundtrip, cost fallback) instead.

**Limitations and things only a real GPU run can confirm:**

- Never executed on GPU yet in this repo: engine load, data-URL multi-image inputs under
  `chat_template_content_format="openai"`, `metrics.first_token_latency`, `num_cached_tokens`,
  `pynvml` availability, actual memory figures and whether the AWQ build answers the cases correctly.
- API compatibility was checked against vLLM `0.21.0` source, the model's `chat_template.jinja` and
  `preprocessor_config.json`; semantic behaviour is unverified.
- NVML sampling is coarse (~0.1 s) and may be unavailable; it is never required for a run to pass.
- Costs are list-price estimates; scaledown billing for one-off `modal run` jobs is not observable
  from the client. Modal's billing report is hourly and per-object.
- A Modal account without a payment method fails at app initialisation (before the local entrypoint
  runs), so no result/ledger file is written and nothing is billed.

## Plan (sequence, not calendar)

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0. Scaffold | repo, venv, pinned Modal setup, cost ledger | **done** |
| 1. Eval-first | NExT-GQA + ActivityNet Captions subsets; metric harness (accuracy, IoU, R@K, abstention); **baseline A** (one-shot VLM) | next |
| 2. Index + retrieve | frame sampling, embeddings on Modal, local FAISS, `search_video`; **baseline B** | |
| 3. CV tools | `inspect_segment`, `detect_objects`, `track_objects`, `localise_event`; **baseline C** (fixed pipeline) | |
| 4. Agent | question analysis, tool selection, iteration, evidence ledger, verification, budget/stopping rule; **agent D** | |
| 5. Evaluation | locked test set; experiments 1–4; ablations (no iteration, no verification, fixed order, budget sweep) | |
| 6. Calibration + demo | risk–coverage, error taxonomy, minimal viewer, write-up | |

Primary benchmark: **NExT-GQA** (answerable + unanswerable questions with temporal grounding
windows). **ActivityNet Captions** is used only for retrieval (R@K), not as a VideoQA benchmark.
