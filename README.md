# Helios — Autonomous Video Investigation Agent

**Research question:** *Can an autonomous agent improve video question-answering accuracy and
temporal grounding by iteratively selecting and using specialised computer-vision tools — and does
it know when it has enough evidence to stop?*

Working title: *Evidence-Grounded Video Question Answering through Autonomous Tool Selection and
Iterative Temporal Investigation.*

Status: **first vertical slice** — cost ledger, a working **Roboflow hosted-inference path** with
the one-shot baseline, a working **agent loop** driven by a Google AI Studio **Gemini controller**,
both evaluated on the synthetic smoke cases, and a hardened **Modal GPU smoke test** that is
currently paused because the Modal account has no accepted payment method.

## Constraints this repo is designed around

- **No local GPU.** Laptop is CPU-only. Inference currently runs on **Roboflow Serverless** hosted
  models (free tier: 10 credits/month, no card). The **Modal** path (pinned self-hosted vLLM on an
  L4) is written and unit-tested but blocked at app start by Modal's payment-method check; it stays
  in the repo for a later self-hosted VLM.
- **Budget: $12–14 total.** Modal spend is real USD; Roboflow usage is metered in credits (free
  tier: 10 credits/month) and valued in USD at the prepaid list price; Gemini controller tokens
  are valued at Google's paid-tier list price (free tier: $0). Every call is appended to
  `results/cost_ledger.jsonl`; check it with `uv run helios-cost`.
- **Evaluation first.** Deterministic validators, no LLM judge; metric harness and baselines come
  before the agent (see plan below).
- **No hard model pin.** `qwen3vl-2b-instruct` is what the Roboflow Serverless tier actually serves
  today; the benchmark records which model produced every number.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                              # Python 3.11 venv in .venv + project install
uv run pytest                                        # unit tests (no network, no GPU)
echo "ROBOFLOW_API_KEY=..." > .env                  # git-ignored; or export ROBOFLOW_API_KEY
echo "GEMINI_API_KEY=..." >> .env                   # Google AI Studio key for the agent controller
uv run helios-bench                                  # Baseline A on the 7 synthetic cases (Roboflow)
uv run helios-bench --strategy agent                 # agent loop: Gemini controller + Roboflow tools
uv run helios-bench --case count_red_last            # one case only
uv run helios-bench --strategy agent --max-steps 4 --thinking-level low   # controller knobs
uv run helios-bench --help                           # --model, --controller-model, --max-steps, --thinking-level, --out, --ledger, --no-ledger
uv run helios-bench --video path/to/clip.mp4 --question "How many red circles are in the last frame?"    # your own video (baseline)
uv run helios-bench --strategy agent --video path/to/clip.mp4 --question "..."                            # agent loop, your video
uv run helios-cost                                   # spend so far vs. budget
```

`.env` is read on first use and never overrides variables already set in the environment. Each API
key is sent only in its own auth header (`Authorization` for Roboflow, `x-goog-api-key` for
Gemini) and is redacted from error messages; it is never printed or written to results.

## Roboflow hosted path (current)

`helios-bench` runs a strategy over the synthetic cases (`src/helios/synthetic.py`) through
Roboflow Serverless `POST https://serverless.roboflow.com/infer/lmm` with
`model_id=qwen3vl-2b-instruct`.

**What the hosted endpoint does and does not do (probed live, 2026-12-22):**

| Behaviour | Result |
| --- | --- |
| Single image | Works: `image={"type": "base64", "value": <plain base64 PNG>}` (a `data:image/png;base64,...` value also works) |
| `type: "url"` with a data URL | HTTP 400 ("non https:// URL is not supported") |
| Text-only | `image` is required; a 64×64 blank white image works and Qwen3-VL answers the text question (17 + 25 → 42) |
| Several images in one request | HTTP 500 for a list of images (base64 or https URLs). The serverless LMM is single-image only; 5xx responses are not billed |
| `qwen25-vl-7b` | HTTP 500 "Model loading failed … model package candidate" |
| Response | `{"inference_id", "time", "resolved_model", "image": {width, height}, "response"}` plus headers `x-processing-time`, `x-model-id`, `x-execution-id` |
| Usage API | `GET api.roboflow.com/usage/plan` works (plan flags only); `POST /{workspace}/billing-usage-report` returns 400 unless folder billing is enabled. Per-call credits are not exposed by the API; the Roboflow app's credit usage chart is authoritative |

So "several frames in one call" is done by compositing them client-side: a labelled **storyboard**
(contact sheet) is sent as the single image.

**Tools** (`FrameTools` in `src/helios/tools.py`; frame indices are positions in the case's frame
list). Every call records an `Observation` (tool, frames shown, prompt, raw answer, provider
execution time, credits, USD, wall time, `inference_id`) and appends one `vlm_call` ledger entry.

| Tool | Sends | Use |
| --- | --- | --- |
| `ask_text(prompt)` | blank image + prompt | text-only questions |
| `look(frame_index, prompt)` | one frame | inspect one frame |
| `storyboard(frame_indices, prompt, labels=None, cols=None)` | labelled contact sheet of those frames (default labels `Frame <i>`; ≤3 in a row, else near-square grid) | several frames across time in one call |
| `scan(frame_indices, predicate)` | one `look` per frame with `Answer with only yes or no.` | per-frame yes/no evidence, aggregated deterministically (`helios.answers.parse_yes_no`) |

**Strategies** (`src/helios/eval_suite.py`). `Strategy` is a small protocol
(`answer(case, tools) -> str`) so agent variants can be dropped in next to the baseline.

- `one_shot` (**Baseline A**): one call per question — `ask_text` for text-only, `look` for a
  single frame, `storyboard` of all frames for multi-frame questions.

**Baseline A result** (`uv run helios-bench`, run `roboflow-one_shot-20261222T213421Z`, 7 cases,
model `qwen3vl-2b-instruct`, `max_new_tokens=128`, one run):

| case | category | tool | raw answer | expected | pass | credits | wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `text_addition` | text | ask_text | 42 | 42 | yes | 0.0010 | 1.42 |
| `single_holding_yes` | single_image | look | yes | yes | yes | 0.0001 | 0.30 |
| `single_holding_no` | single_image | look | no | no | yes | 0.0001 | 0.68 |
| `count_red_last` | multi_image | storyboard | "…there are **5** red circles in the last frame." | 3 | **no** | 0.0005 | 0.94 |
| `pickup_first_lift` | multi_image | storyboard | Frame 4 | 4 | yes | 0.0003 | 0.48 |
| `pickup_before_after` | multi_image | storyboard | before | before | yes | 0.0002 | 0.48 |
| `last_frame_state` | multi_image | storyboard | carried | carried | yes | 0.0002 | 0.79 |

**6/7 (85.7%)** — text 1/1, single_image 2/2, multi_image 3/4. 7 calls, 1.17 s provider execution
time (0.50 s of it in the first, cold call), 2.34e-3 credits ≈ **$0.0094** imputed. The only miss
is the count case: the 2B model miscounts the three red circles in the storyboard and says 5.
An earlier run before the `x-processing-time` header was parsed gave the same 6/7 with 0.69 s
(body `time` instead of the header).

Caveats: n = 7 synthetic cases, one run, one model. During probing the same 2B model was visibly
unstable across prompt phrasings on the hardest case ("first lifted": storyboard answered
"Frame 4" in the benchmark and "Frame 3" with a different sheet layout; per-frame predicates for
"lifted off the floor" flip between frames depending on the phrasing). Single-run case-level
differences should not be read as effects.

### Your own videos (`--video`)

You can point the workflow at a real video file instead of the synthetic cases:

```bash
uv run helios-bench --video data/clip.mp4 --question "How many red circles are in the last frame?"
uv run helios-bench --strategy agent --video data/clip.mp4 --question "Is the person holding a bag?" \
    --expected yes --answer-type yes_no          # graded yes/no
uv run helios-bench --video data/clip.mp4 --question "Does the person pick up the bag before or after \
    walking away with it?" --expected before --answer-type choice --options before,after
```

`helios.video.extract_frames` decodes the video with **ffmpeg** (installed here via WSL; on Windows
install it from https://ffmpeg.org or run `uv pip install imageio-ffmpeg` for a bundled binary) and
samples a **bounded set of frames** — the video is never fully ingested. By default it takes 12
frames spread evenly across the whole timeline (`--frames N` sets the count, e.g. `--frames 16`).
For per-second density on short clips, `--fps 2` samples every 0.5 s instead (`--fps` and
`--frames` are mutually exclusive); `--max-frames` hard-caps the result in either mode. The sampled
frames are sent to Roboflow just like the synthetic ones — one `look` per frame, or a labelled
`storyboard` contact sheet when several are shown at once — so the hosted endpoint still only ever
sees one image per call. Every call is a normal `vlm_call` in the ledger; the per-case result gains
a `source` object (`kind: "video"`, `video_path`, `sampling` (`"uniform"` or `"per_second"`),
`n_frames`, `sample_fps`/`n_frames_target` as appropriate, resolution, `duration_s`, native
`source_fps`).

Grading is optional: all sampled frames make up a single `multi_image` case, and if you pass
`--expected` with `--answer-type`/`--options` the answer is checked like the synthetic cases.
Without an expected answer the case is **ungraded** (`freeform`): the report shows `n/a`, accuracy is
printed as `n/a`, and the case is excluded from the summary — the question is still answered and all
costs are still recorded.

**Result JSON** (`results/roboflow-<strategy>-<UTC>.json`, git-ignored, `schema_version: 1`),
abridged:

```json
{
  "schema_version": 1,
  "run_id": "roboflow-one_shot-20261222T213421Z",
  "strategy": "one_shot",
  "provider": "roboflow_serverless",
  "base_url": "https://serverless.roboflow.com",
  "config": {"model_id": "qwen3vl-2b-instruct", "max_new_tokens": 128, "n_cases_requested": 7},
  "started_utc": "...", "finished_utc": "...", "wall_s": 5.0989, "aborted": null,
  "summary": {
    "n_cases": 7, "n_passed": 6, "accuracy": 0.8571, "n_errors": 0,
    "by_category": {"text": {"n_cases": 1, "n_passed": 1, "accuracy": 1.0}, "...": {}},
    "n_calls": 7, "provider_execution_seconds": 1.1714,
    "call_wall_s": {"n": 7, "mean": 0.7083, "median": 0.6711, "min": 0.2973, "max": 1.3902, "stdev": 0.3685},
    "cost": {"basis": "estimate", "provider_reported_timing": true, "credits": 0.00234274, "usd": 0.009371,
             "usd_per_credit": 4.0, "free_tier_credits_per_month": 10.0, "assumptions": ["..."]}
  },
  "cases": [
    {"case_id": "pickup_first_lift", "category": "multi_image", "scene": "pickup", "frame_indices": [0,1,2,3,4,5],
     "question": "...", "expected": "4", "answer_type": "integer", "raw_answer": "Frame 4", "answer": "frame 4",
     "passed": true, "error": null, "wall_s": 0.4793, "n_calls": 1, "credits": 0.00026728, "usd": 0.001069,
     "observations": [{"tool": "storyboard", "frame_indices": [0,1,2,3,4,5], "prompt": "...", "answer": "Frame 4",
                       "model_id": "qwen3vl-2b-instruct", "inference_id": "...", "wall_s": 0.4506,
                       "execution_seconds": 0.133642, "seconds_basis": "x-processing-time_header",
                       "provider_reported_timing": true, "credits": 0.00026728, "usd": 0.001069, "attempts": 1}]}
  ]
}
```

A failed case records `error: {"type": "RoboflowError", "status_code": ..., "message": ...}` and
the suite continues; HTTP 401/403 stops the suite (`aborted`) because every later case would fail
the same way. Failed requests are not billed and are not logged to the ledger.

### Roboflow cost model (checked 2026-12-22)

- Hosted VLMs are billed **1 credit per 500 execution seconds** (0.002 credits/s) on Roboflow
  Serverless, whatever the prompt or output length
  (docs: serverless-api/model-pricing). Other hosted models are priced per 1,000 images; not used
  yet.
- Execution seconds come from the `x-processing-time` response header (falling back to the body's
  `time` field). Wall time (network, queueing) is recorded but not billed. If both provider
  timings are missing, wall time is used as a labelled upper-bound fallback. These numbers are
  provider-reported **timings**, not provider-reported billing. No per-call minimum is applied
  (a 0.1 s minimum would at most double credits for the fastest calls).
- Credits are valued at **$4.00** each (prepaid list price, "starting at $4"). The free tier
  grants **10 credits/month at $0** with no card; `usd` in the ledger is the replacement value of
  credits consumed, not a charge. 10 credits = 5,000 execution seconds (tens of thousands of
  calls at the 0.05–0.25 s per warm call seen here).
- Failed requests (408/429/5xx, transport errors) are not billed; the client retries them up to 3
  attempts with 0.5 s / 1.0 s backoff. Other 4xx are not retried.
- `helios-cost` sums imputed USD across Modal, Roboflow and Gemini controller entries and prints
  `Roboflow credits (est.): X (free tier includes 10/month)`; controller calls show up as
  `controller_call`.
- Third-party models in Workflows (OpenAI/Anthropic/Gemini/Grok and OpenRouter at $2 OpenRouter
  usage per credit) are billed at token rates on roboflow.com/credits, but **the Roboflow-managed
  key is paid-plan only**: on this free-tier workspace an `openrouter@v3` block and a
  `google_gemini@v6` block using `rf_key:account` both returned HTTP 403 ("Roboflow-managed ...
  API keys are only available to workspaces on a paid plan"; probed 2026-12-22). Third-party
  models need your own provider key; the free-tier 10 credits cover Roboflow-hosted models only.

## Agent loop (Gemini controller)

`helios-bench --strategy agent` replaces the single call with a bounded tool-selection loop
(`AgentController` in `src/helios/agent.py`). A controller LLM reads the question, chooses one
`FrameTools` action per turn, reads the observation, and stops with a final answer. Controller
calls go straight to the Google AI Studio Gemini API through `src/helios/gemini.py`
(`POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`,
`x-goog-api-key` header, key from `GEMINI_API_KEY` in `.env` or the environment).

**Live probes (2026-12-22):**

| Check | Result |
| --- | --- |
| `GET /v1beta/models` | 200, 75 models for this key |
| `gemini-2.5-flash-lite` | HTTP 404: "no longer available to new users ... use models/gemini-3.5-flash-lite" |
| `gemini-3.5-flash-lite`, no `thinkingConfig` | one call returned a transient HTTP 503 ("high demand"); the client retries 429/5xx and transport errors (3 attempts, 0.5 s / 1.0 s backoff) |
| `gemini-3.5-flash-lite` + `thinkingConfig: {thinkingLevel: "minimal"}` | 200; `pong` in 1.41 s; 14 prompt / 1 candidate tokens, no `thoughtsTokenCount` |
| `thinkingLevel: "high"` | 200; `thoughtsTokenCount: 94`, `totalTokenCount: 109` = 14 prompt + 1 candidate + 94 thoughts |
| `responseMimeType: "application/json"` + `responseSchema` | 200; returns one JSON object matching the schema |
| Multi-turn loop without echoing `thoughtSignature` | 200 on both turns |

**Action contract.** Each controller reply is one JSON object validated by `parse_action`:
`{"action": "look", "frame_indices": [i], "prompt": "..."}` (one frame),
`{"action": "storyboard", "frame_indices": [i, j, ...], "prompt": "..."}` (contact sheet),
`{"action": "scan", "frame_indices": [...], "prompt": "<yes/no predicate>"}` (one `look` per
frame; the observation also includes a deterministic `yes=[...], no=[...], unclear=[...]` read
via `parse_yes_no`), `{"action": "ask_text", "prompt": "..."}`, or
`{"action": "final", "answer": "..."}`. The reply format is enforced with Gemini's
`responseMimeType: "application/json"` + `responseSchema`; an invalid reply (bad JSON, bad frame
index, empty prompt/answer) is fed back as a correction message and consumes one step.

**Loop and stopping rule.** `--max-steps` (default 6) bounds controller replies per case,
including the final answer. The last allowed reply uses a `final`-only schema and system
instruction, so a case always ends with an answer or an `AgentError`; `--max-steps 1` means
answer with no tools. Every tool call is a normal `vlm_call` in the ledger; every successful
controller call is logged as one `controller_call` entry (model, prompt/completion tokens, USD,
`candidate_tokens`, `thought_tokens`, `thinking_level`, `response_id`, `attempts`,
`forced_final`). The per-case result JSON gains `controller` (the full step trace: reply text,
action, observation, tokens, USD) and `controller_usd`; `usd` is tools + controller. Failed calls
are not logged; a `GeminiError` is recorded per case and HTTP 401/403 aborts the suite.

**Controller cost model (checked 2026-12-22).**

- Token counts are provider-reported (`usageMetadata`: `promptTokenCount`,
  `candidatesTokenCount`, `thoughtsTokenCount`). Thinking tokens are billed at the output rate,
  so `completion_tokens = candidatesTokenCount + thoughtsTokenCount`.
- `gemini-3.5-flash-lite` (default; `--controller-model` overrides): paid-tier list **$0.30/M
  input, $2.50/M output**; the free tier is **free of charge** (free-tier prompts/outputs may be
  used by Google to improve its products). `gemini-3.1-flash-lite` is also priced in config
  ($0.25/M input, $1.50/M output).
- The ledger values tokens at the paid-tier list price for budget accounting; on the free tier
  `usd` is the list value of the tokens used, not a charge. Reconcile with Google AI Studio usage.
- Free-tier rate limits vary by model (requests/tokens per minute, requests per day; the daily
  quota resets at midnight Pacific); see AI Studio's rate-limit page for the live numbers.

**Agent result** (`uv run helios-bench --strategy agent`, run
`roboflow-agent-20261222T221035Z`, 7 cases, controller `gemini-3.5-flash-lite` at
`thinkingLevel=minimal`, `max_steps=6`, `max_output_tokens=512`, same Roboflow model as baseline,
one run):

| case | category | steps | tool calls | raw answer | expected | pass | wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `text_addition` | text | 1 | 0 | 42 | 42 | yes | 3.25 |
| `single_holding_yes` | single_image | 2 | 1 look | yes | yes | yes | 3.00 |
| `single_holding_no` | single_image | 2 | 1 look | no | no | yes | 10.02 |
| `count_red_last` | multi_image | 3 | 2 look | 5 | 3 | **no** | 4.72 |
| `pickup_first_lift` | multi_image | 2 | 1 storyboard | 3 | 4 | **no** | 3.04 |
| `pickup_before_after` | multi_image | 2 | 1 storyboard | before | before | yes | 5.92 |
| `last_frame_state` | multi_image | 2 | 1 look | carried | carried | yes | 6.46 |

**5/7 (71.4%)** — text 1/1, single_image 2/2, multi_image 2/4. Controller: 14 calls, 6,405 in /
446 out tokens (0 thinking tokens), est. **$0.0030** at paid-tier list. Tools: 7 Roboflow calls,
1.859 s provider execution, 0.0037 credits ≈ **$0.0149** imputed. Total est. **$0.0179**; wall
36.43 s. The one-shot baseline scored 6/7 on the same 7 cases.

Both misses come from trusting the 2B Roboflow VLM, not from loop errors. On `count_red_last`
the first `look` answered "I can't see the image, but I can help you count the red circles in
it."; the controller retried `look` with a rewording and the model then returned a confident "5"
(an earlier single-case agent run, `roboflow-agent-20261222T221018Z`, got 3 from one `look`). On
`pickup_first_lift` the storyboard observation said "first lifted ... in Frame 3" and also
claimed frame 4 was still on the floor; the controller repeated the claim. Earlier probing
already showed the 2B storyboard's "first lifted" answer flipping between Frame 3 and Frame 4
with prompt and layout. n = 7, one run: this is not evidence that the agent beats one-shot.

## Modal path (paused: payment method required)

`modal_app/` holds the self-hosted alternative: `cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit` at
revision `914bc902ca94c0135be5aa70f25a616bfc853140` served by vLLM `0.21.0` on one L4
(`max_model_len=8192`, `--enforce-eager`, `GPU_MEMORY_UTILIZATION=0.85`; fallback
`Qwen/Qwen2.5-VL-7B-Instruct-AWQ`). Weights are cached in the Modal Volume `helios-hf-cache`.

```bash
uv run modal run modal_app/smoke.py                 # GPU smoke test and microbenchmark (default 3 reps)
uv run modal run modal_app/smoke.py --reps 5        # 5 timed runs per case (1..10)
uv run modal billing report --for today --resolution h --show-resources --json
uv run modal deploy modal_app/vllm_server.py        # OpenAI-compatible endpoint, scale-to-zero
uv run modal app stop helios
```

**Blocked:** app initialisation fails with `InvalidError('Please add a payment method to use L4
GPU functions.')` before the local entrypoint runs, so nothing is billed and no result or ledger
file is written. A Modal account needs an accepted payment method before any GPU function can
even be created.

`modal_app/smoke.py` runs one short L4 job (`scaledown_window=15 s`, `max_containers=1`) and writes
`results/smoke-<UTC>.json`, one ledger line, and prints a summary. It answers: does the pinned
model load on the configured GPU, can it handle text / single-image / multi-image inputs, what
does it cost in memory and time, and how much did the run cost?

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

**Cases** (`src/helios/synthetic.py`, deterministic Pillow frames): text arithmetic; single-image
holding yes/no (lifted frame vs. not-yet-lifted frame); multi-image red-circle counting; pickup
frame index (first lift = 4); temporal ordering (before/after); last-frame state (floor/carried).
Each case has a unique id, description, frame list, expected answer, and a deterministic validator
(`helios/answers.py`): integers accept "4", "Frame 4", "The answer is 4." but reject "4 or 5",
"frames 0 to 5", "14", "4.0"; yes/no rejects ambiguous answers containing both; choice accepts an
option word only if no other option word is present.

**Cost estimate** (`estimate_gpu_job_cost` in `helios/cost.py`, assumptions embedded in every JSON):

- point estimate = queue+startup + container work = remote finished − local spawned, at the requested
  GPU's Modal list price (includes the unobservable queue wait as a conservative margin);
- upper bound = point estimate + `scaledown_window_s` (15 s);
- if remote timestamps are missing (call failed) the whole client round trip is used as a fallback;
- the ledger entry stores the point estimate (`usd`, `gpu_seconds`) and the full breakdown in
  `meta.cost_estimate`; a failed call logs `label="smoke_failed"`;
- reconcile against `uv run modal billing report --for today --resolution h --show-resources --json`
  (hourly buckets per workspace object — cannot be attributed to one function call).

Modal list prices used (USD per GPU-second): L4 0.000206, L40S 0.000553, A100 40GB 0.000608,
H100 0.001192.

**Limitations and things only a real GPU run can confirm:**

- Never executed on GPU yet in this repo: engine load, data-URL multi-image inputs under
  `chat_template_content_format="openai"`, `metrics.first_token_latency`, `num_cached_tokens`,
  `pynvml` availability, actual memory figures and whether the AWQ build answers the cases correctly.
- API compatibility was checked against vLLM `0.21.0` source, the model's `chat_template.jinja` and
  `preprocessor_config.json`; semantic behaviour is unverified.
- NVML sampling is coarse (~0.1 s) and may be unavailable; it is never required for a run to pass.
- Costs are list-price estimates; scaledown billing for one-off `modal run` jobs is not observable
  from the client. Modal's billing report is hourly and per-object.

## Repo layout

```
Helios/
├── pyproject.toml / uv.lock / .python-version
├── src/helios/
│   ├── config.py          # paths, budget, Modal GPU prices, Roboflow prices, .env loader
│   ├── cost.py            # CostLedger (JSONL), GPU job + Roboflow VLM cost estimates, helios-cost
│   ├── answers.py         # answer normalisation, parse_yes_no, integer / yes-no / choice validators
│   ├── bench.py           # latency statistics, SmokeCase, atomic JSON writer
│   ├── media.py           # PNG base64 encoding, blank image, labelled contact sheets
│   ├── roboflow.py        # Roboflow Serverless /infer/lmm client (auth, retries, timings)
│   ├── gemini.py          # Google AI Studio generateContent client (controller LLM)
│   ├── agent.py           # AgentController: JSON action loop over FrameTools, trace, stopping rule
│   ├── tools.py           # FrameTools: ask_text / look / storyboard / scan + Observation
│   ├── synthetic.py       # deterministic synthetic frames, smoke cases
│   ├── video.py           # --video mode: ffmpeg frame extraction + ffprobe metadata
│   ├── eval_suite.py      # Strategy protocol, OneShotBaseline, suite runner, helios-bench CLI
│   # next: dataset loaders, frame sampling, data/ videos, verification, budget-aware stopping, metrics
├── modal_app/
│   ├── common.py          # pinned VLM, GPU, volumes, vllm_image
│   ├── smoke.py           # GPU smoke test and microbenchmark (modal run)
│   └── vllm_server.py     # OpenAI-compatible vLLM endpoint (modal deploy)
├── tests/                 # pytest suite (no network, no GPU needed)
├── results/               # cost_ledger.jsonl + run artifacts (git-ignored)
├── data/                  # datasets, videos, frames, indexes (git-ignored)
└── configs/
```

## Plan (sequence, not calendar)

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0. Scaffold | repo, venv, pinned Modal setup, cost ledger | **done** |
| 1. Eval-first | NExT-GQA + ActivityNet Captions subsets; metric harness (accuracy, IoU, R@K, abstention); **baseline A** (one-shot VLM) | baseline A on synthetic cases **done**; real datasets + metrics next |
| 2. Index + retrieve | frame sampling, embeddings on Modal, local FAISS, `search_video`; **baseline B** | |
| 3. CV tools | `inspect_segment`, `detect_objects`, `track_objects`, `localise_event`; **baseline C** (fixed pipeline) | |
| 4. Agent | question analysis, tool selection, iteration, evidence ledger, verification, budget/stopping rule; **agent D** | controller loop + JSON action schema + step bound on synthetic cases **done**; evidence ledger on real videos, verification and budget-aware stopping next |
| 5. Evaluation | locked test set; experiments 1–4; ablations (no iteration, no verification, fixed order, budget sweep) | |
| 6. Calibration + demo | risk–coverage, error taxonomy, minimal viewer, write-up | |

Primary benchmark: **NExT-GQA** (answerable + unanswerable questions with temporal grounding
windows). **ActivityNet Captions** is used only for retrieval (R@K), not as a VideoQA benchmark.
