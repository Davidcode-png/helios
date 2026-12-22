# Helios — Autonomous Video Investigation Agent

**Research question:** *Can an autonomous agent improve video question-answering accuracy and
temporal grounding by iteratively selecting and using specialised computer-vision tools — and does
it know when it has enough evidence to stop?*

Working title: *Evidence-Grounded Video Question Answering through Autonomous Tool Selection and
Iterative Temporal Investigation.*

Status: **M0 — scaffold, cost ledger, Modal GPU smoke test** (nothing else is built yet).

## Constraints this repo is designed around

- **No local GPU.** Laptop is CPU-only; all model inference runs on **Modal** (serverless GPU),
  driven from this repo. Local Python runs the agent loop, evaluation harness and data plumbing.
- **Budget: $12–14 of Modal credit for the whole test project.** Every paid run logs to
  `results/cost_ledger.jsonl`; check it with `uv run helios-cost`.
- **Evaluation first.** Metric harness and baselines are built before the agent (see plan below).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and a logged-in Modal CLI (`modal token new` if needed).

```bash
uv sync                                   # Python 3.11 venv in .venv + project install
uv run pytest                             # unit tests (cost ledger, no GPU)
uv run modal run modal_app/smoke.py       # GPU smoke test: pinned VLM on one L4 (~a few cents)
uv run helios-cost                        # spend so far vs. budget
```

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
│   └── cost.py            # CostLedger (JSONL) + helios-cost CLI
│   # next: datasets/, video/, tools/, agent/, evaluation/, vlm client
├── modal_app/
│   ├── common.py          # pinned VLM, GPU, volumes, image
│   ├── smoke.py           # GPU smoke test (modal run)
│   └── vllm_server.py     # OpenAI-compatible vLLM endpoint (modal deploy)
├── tests/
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
input (`SCALEDOWN_SECONDS` in `modal_app/common.py`). The smoke job estimates billable time as
client-side round trip + scaledown tail, which is deliberately conservative.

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
| Frame size | 448×256 (~150–250 visual tokens per frame) → 6 frames ≈ 1–2k prompt tokens |
| Fallback | `Qwen/Qwen2.5-VL-7B-Instruct-AWQ` if the AWQ build misbehaves |

Weights are cached in the Modal Volume `helios-hf-cache` (`/root/.cache/huggingface`) so cold
starts do not re-download 7 GB.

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
