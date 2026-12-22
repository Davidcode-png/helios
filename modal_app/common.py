"""Shared Modal settings: app, volumes, pinned VLM, image.

Everything in here is imported both by the local Modal client (when a script
is loaded) and inside remote containers (via ``add_local_python_source``), so
keep it free of local-only dependencies.
"""

from __future__ import annotations

import modal

APP_NAME = "helios"
app = modal.App(APP_NAME)

# --- Pinned VLM -------------------------------------------------------------
# Qwen3-VL-8B-Instruct, 4-bit AWQ (compressed-tensors), ~7.2 GB on disk.
# Fallback if this build misbehaves in vLLM: "Qwen/Qwen2.5-VL-7B-Instruct-AWQ".
MODEL_ID = "cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit"
MODEL_REVISION = "914bc902ca94c0135be5aa70f25a616bfc853140"
SERVED_MODEL_NAME = "qwen3-vl-8b-awq"

VLLM_VERSION = "0.21.0"
GPU = "L4"  # 24 GB, $0.000206/s at list price -> $0.74/hr

# --- Server limits (cheap by design) ----------------------------------------
VLLM_PORT = 8000
MAX_MODEL_LEN = 8192  # frames are resized client-side; 8k is plenty and saves KV memory
MAX_NUM_SEQS = 8
LIMIT_MM_PER_PROMPT = {"image": 16, "video": 0}
SCALEDOWN_SECONDS = 60  # idle tail after last request before the GPU shuts down (billed)

# --- Volumes ----------------------------------------------------------------
# Model weights must be cached here, otherwise every cold start re-downloads 7 GB.
hf_cache = modal.Volume.from_name("helios-hf-cache", create_if_missing=True)
HF_CACHE_PATH = "/root/.cache/huggingface"

VOLUMES = {HF_CACHE_PATH: hf_cache}

# --- Image ------------------------------------------------------------------
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "pillow")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("modal_app")
)
