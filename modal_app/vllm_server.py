"""OpenAI-compatible vLLM endpoint for the pinned VLM.

Deploy: uv run modal deploy modal_app/vllm_server.py
Stop:   uv run modal app stop helios
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import modal

from modal_app.common import (
    GPU,
    GPU_MEMORY_UTILIZATION,
    LIMIT_MM_PER_PROMPT,
    MAX_MODEL_LEN,
    MAX_NUM_SEQS,
    MODEL_ID,
    MODEL_REVISION,
    SCALEDOWN_SECONDS,
    SERVED_MODEL_NAME,
    VLLM_PORT,
    VOLUMES,
    app,
    vllm_image,
)


@app.function(
    image=vllm_image,
    gpu=GPU,
    volumes=VOLUMES,
    max_containers=1,
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=20 * 60,
)
@modal.concurrent(max_inputs=MAX_NUM_SEQS)
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * 60)
def serve() -> None:
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--revision",
        MODEL_REVISION,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--limit-mm-per-prompt",
        json.dumps(LIMIT_MM_PER_PROMPT),
        "--enforce-eager",
        "--disable-log-requests",
    ]
    print("launching:", " ".join(cmd), flush=True)
    subprocess.Popen(cmd)
