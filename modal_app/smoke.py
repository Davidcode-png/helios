"""GPU smoke test for the pinned Helios VLM.

Answers four questions before any real pilot data is touched:
  1. Does the pinned model load and run on a single Modal L4?
  2. How long is a cold start (image build excluded, weights cached on the Volume)?
  3. How many GPU-seconds does one multi-frame VLM call take, and how big is the
     prompt in tokens?
  4. Does it get a few synthetic multi-frame questions right (sanity check only)?

Run from the repo root:
    uv run modal run modal_app/smoke.py

Cost: a few cents (one L4 container for a couple of minutes; see results/cost_ledger.jsonl).
The first run also downloads ~7.2 GB of weights into the ``helios-hf-cache`` Volume,
which later cold starts reuse.
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

# Make `import modal_app.common` work both for `modal run modal_app/smoke.py`
# from the repo root and from inside a remote container.
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from PIL import Image, ImageDraw

from modal_app.common import (
    GPU,
    LIMIT_MM_PER_PROMPT,
    MAX_MODEL_LEN,
    MAX_NUM_SEQS,
    MODEL_ID,
    MODEL_REVISION,
    SCALEDOWN_SECONDS,
    VOLUMES,
    app,
    vllm_image,
)

FRAME_W, FRAME_H = 448, 256  # ~150-250 visual tokens per frame for Qwen-VL; keeps prompts tiny
SAMPLING = {"temperature": 0.0, "max_tokens": 64, "seed": 0}
WARMUP_PROMPT = "Reply with the single word: ready"


# ---------------------------------------------------------------------------
# Synthetic frames (drawn inside the container with Pillow)
# ---------------------------------------------------------------------------
def _blank_frame():
    img = Image.new("RGB", (FRAME_W, FRAME_H), (236, 238, 242))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 196, FRAME_W, FRAME_H], fill=(204, 206, 212))  # floor
    return img, d


def _draw_person(d, x: int, *, right_arm: str = "down", leg_split: int = 0) -> None:
    """Stick figure. right_arm: 'down' | 'reaching' | 'holding' | 'carrying'."""
    shirt = (44, 70, 170)
    d.ellipse([x - 14, 62, x + 14, 90], fill=(232, 190, 150), outline=(60, 50, 40), width=2)
    d.rounded_rectangle([x - 13, 90, x + 13, 152], radius=5, fill=shirt)
    d.line([x - 6, 152, x - 8 - leg_split, 198], fill=(34, 44, 110), width=7)
    d.line([x + 6, 152, x + 8 + leg_split, 198], fill=(34, 44, 110), width=7)
    d.line([x - 13, 100, x - 26, 140], fill=shirt, width=6)  # left arm, always down
    if right_arm == "down":
        d.line([x + 13, 100, x + 26, 140], fill=shirt, width=6)
    elif right_arm == "reaching":
        d.line([x + 13, 100, x + 58, 172], fill=shirt, width=6)
    elif right_arm == "holding":
        d.line([x + 13, 100, x + 44, 128], fill=shirt, width=6)
    elif right_arm == "carrying":
        d.line([x + 13, 100, x + 24, 140], fill=shirt, width=6)


def _draw_bag(d, left: int, top: int) -> None:
    d.rounded_rectangle([left, top, left + 46, top + 40], radius=6, fill=(139, 94, 52), outline=(84, 54, 28), width=3)
    d.arc([left + 10, top - 14, left + 36, top + 10], start=180, end=360, fill=(84, 54, 28), width=4)  # handle


def pickup_scene() -> list[Image.Image]:
    """Six frames: person walks to a bag, reaches down, lifts it, carries it away."""
    frames: list[Image.Image] = []
    for i in range(6):
        img, d = _blank_frame()
        if i == 0:
            _draw_person(d, 90)
            _draw_bag(d, 330, 180)
        elif i == 1:
            _draw_person(d, 190, leg_split=6)
            _draw_bag(d, 330, 180)
        elif i == 2:
            _draw_person(d, 286)
            _draw_bag(d, 330, 180)
        elif i == 3:
            _draw_person(d, 286, right_arm="reaching")
            _draw_bag(d, 330, 180)
        elif i == 4:
            _draw_person(d, 286, right_arm="holding")
            _draw_bag(d, 318, 92)
        else:
            _draw_person(d, 196, right_arm="carrying", leg_split=6)
            _draw_bag(d, 222, 104)
        frames.append(img)
    return frames


def circle_scene() -> list[Image.Image]:
    """Three frames; the number of red circles grows from 2 -> 2 -> 3."""
    layout = [
        [("red", 100), ("blue", 180), ("red", 260)],
        [("red", 80), ("blue", 160), ("blue", 240), ("red", 320)],
        [("red", 70), ("red", 150), ("blue", 230), ("red", 310), ("blue", 385)],
    ]
    frames: list[Image.Image] = []
    for items in layout:
        img, d = _blank_frame()
        for color, cx in items:
            fill = (215, 40, 40) if color == "red" else (40, 80, 210)
            d.ellipse([cx - 22, 108, cx + 22, 152], fill=fill, outline=(40, 40, 40), width=2)
        frames.append(img)
    return frames


def _png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _build_cases() -> list[dict]:
    pickup = pickup_scene()
    circles = circle_scene()
    return [
        {
            "name": "circle_count_3f",
            "frames": circles,
            "question": "These are three sequential frames from a video. How many red circles are in the LAST frame? Answer with only a number.",
            "expected": "3",
        },
        {
            "name": "pickup_when_6f",
            "frames": pickup,
            "question": "These are six sequential frames from a video, numbered 0 to 5 in order. A person picks up a brown bag. In which frame number is the bag first lifted off the floor? Answer with only the frame number.",
            "expected": "4",
        },
        {
            "name": "holding_1f",
            "frames": [pickup[4]],
            "question": "Is the person holding a bag in this image? Answer with only yes or no.",
            "expected": "yes",
        },
        {
            "name": "pickup_when_6f_repeat",
            "frames": pickup,
            "question": "These are six sequential frames from a video, numbered 0 to 5 in order. A person picks up a brown bag. In which frame number is the bag first lifted off the floor? Answer with only the frame number.",
            "expected": "4",
        },
    ]


def _normalise(text: str) -> str:
    t = text.strip().lower()
    if "</think>" in t:
        t = t.split("</think>")[-1].strip()
    return t.rstrip(".! ")


# ---------------------------------------------------------------------------
# Remote GPU function
# ---------------------------------------------------------------------------
@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes=VOLUMES,
    timeout=30 * 60,
    max_containers=1,
    scaledown_window=15,
)
def smoke() -> dict:
    t_start = time.perf_counter()

    import torch
    from vllm import LLM, SamplingParams

    env = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "gpu": GPU,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-cuda",
    }

    # 1) Load (downloads weights into the HF cache Volume on first run only).
    t0 = time.perf_counter()
    llm = LLM(
        model=MODEL_ID,
        revision=MODEL_REVISION,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        limit_mm_per_prompt=LIMIT_MM_PER_PROMPT,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
    )
    init_s = time.perf_counter() - t0
    env["torch_max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    sp = SamplingParams(**SAMPLING)

    # 2) Warm-up call: pays first-call CUDA/kernel overhead so case timings are steady-state.
    t0 = time.perf_counter()
    llm.chat([{"role": "user", "content": WARMUP_PROMPT}], sp, use_tqdm=False)
    warmup_s = time.perf_counter() - t0

    # 3) Timed cases.
    results: list[dict] = []
    for case in _build_cases():
        content: list[dict] = [
            {"type": "image_url", "image_url": {"url": _png_data_url(img)}} for img in case["frames"]
        ]
        content.append({"type": "text", "text": case["question"]})
        messages = [{"role": "user", "content": content}]

        t0 = time.perf_counter()
        out = llm.chat(messages, sp, use_tqdm=False)
        latency_s = time.perf_counter() - t0

        ro = out[0]
        answer = _normalise(ro.outputs[0].text)
        prompt_tokens = len(getattr(ro, "prompt_token_ids", None) or [])
        completion_tokens = len(ro.outputs[0].token_ids)
        results.append(
            {
                "name": case["name"],
                "n_frames": len(case["frames"]),
                "latency_s": round(latency_s, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "answer": answer,
                "expected": case["expected"],
                "correct": answer == case["expected"],
                "raw": ro.outputs[0].text,
            }
        )

    wall_s = time.perf_counter() - t_start
    return {
        "env": env,
        "init_seconds": round(init_s, 2),
        "warmup_seconds": round(warmup_s, 2),
        "function_wall_seconds": round(wall_s, 2),
        "results": results,
    }


# ---------------------------------------------------------------------------
# Local entrypoint: runs the job, writes ledger + results, prints the report
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main() -> None:
    from helios import config
    from helios.cost import CostEntry, CostLedger, gpu_cost_usd, utc_now_iso

    started = utc_now_iso()
    run_id = "smoke-" + started.replace(":", "").replace("-", "")
    print(f"[{run_id}] launching smoke job on Modal ({GPU}) ... (first run downloads ~7 GB of weights)")

    t0 = time.perf_counter()
    payload = smoke.remote()
    roundtrip_s = time.perf_counter() - t0

    # Conservative estimate of billable GPU time: the client-side round trip
    # (includes container load + scheduling) plus the scaledown tail.
    gpu_seconds = roundtrip_s + SCALEDOWN_SECONDS
    usd = gpu_cost_usd(GPU, gpu_seconds)

    ledger = CostLedger()
    entry = CostEntry(
        ts=started,
        run_id=run_id,
        kind="gpu_job",
        label="smoke",
        usd=round(usd, 6),
        gpu_seconds=round(gpu_seconds, 1),
        gpu=GPU,
        wall_seconds=round(roundtrip_s, 1),
        model=payload["env"]["model"],
        meta={
            "revision": payload["env"]["revision"],
            "init_seconds": payload["init_seconds"],
            "warmup_seconds": payload["warmup_seconds"],
            "function_wall_seconds": payload["function_wall_seconds"],
            "answers": {r["name"]: r["answer"] for r in payload["results"]},
            "correct": {r["name"]: r["correct"] for r in payload["results"]},
        },
    )
    ledger.log(entry)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.RESULTS_DIR / f"{run_id}.json"
    out_path.write_text(
        json.dumps({"entry": entry.__dict__, "payload": payload}, indent=2), encoding="utf-8"
    )

    env = payload["env"]
    print()
    print(f"model      : {env['model']} @ {env['revision'][:12]}")
    print(f"gpu        : {env['gpu']} -> {env['device']}  (peak torch alloc {env['torch_max_mem_gb']} GB)")
    print(f"model load : {payload['init_seconds']} s (first run includes 7 GB download)")
    print(f"warm-up    : {payload['warmup_seconds']} s")
    print()
    print(f"{'case':<24} {'frames':>6} {'latency_s':>9} {'prompt_tok':>10} {'comp_tok':>8}  {'answer':<10} {'ok':>5}")
    for r in payload["results"]:
        print(
            f"{r['name']:<24} {r['n_frames']:>6} {r['latency_s']:>9.2f} {r['prompt_tokens']:>10} "
            f"{r['completion_tokens']:>8}  {r['answer'][:10]:<10} {r['correct']!s:>5}"
        )
    print()
    print(f"function wall : {payload['function_wall_seconds']} s")
    print(f"round trip    : {roundtrip_s:.1f} s  (billed estimate incl. {SCALEDOWN_SECONDS}s scaledown tail: {gpu_seconds:.1f} s)")
    print(f"cost estimate : ${usd:.4f} at ${config.GPU_USD_PER_SECOND[GPU] * 3600:.2f}/GPU-hr")
    print(f"saved         : {out_path}")
    print()
    print(ledger.summary())
