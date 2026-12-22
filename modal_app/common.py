"""Shared Modal settings: app, volumes, pinned VLM, image."""

from __future__ import annotations

import modal

APP_NAME = "helios"
app = modal.App(APP_NAME)

MODEL_ID = "cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit"
MODEL_REVISION = "914bc902ca94c0135be5aa70f25a616bfc853140"
SERVED_MODEL_NAME = "qwen3-vl-8b-awq"
VLLM_VERSION = "0.21.0"
GPU = "L4"

VLLM_PORT = 8000
MAX_MODEL_LEN = 8192
MAX_NUM_SEQS = 8
LIMIT_MM_PER_PROMPT = {"image": 16, "video": 0}
GPU_MEMORY_UTILIZATION = 0.85
SCALEDOWN_SECONDS = 60

hf_cache = modal.Volume.from_name("helios-hf-cache", create_if_missing=True)
HF_CACHE_PATH = "/root/.cache/huggingface"
VOLUMES = {HF_CACHE_PATH: hf_cache}

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "pillow")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("modal_app", "helios")
)
