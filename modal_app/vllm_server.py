"""OpenAI-compatible vLLM server for the pinned Helios VLM.

Scale-to-zero, at most one L4 replica. The agent loop and later the pilot call
it through any OpenAI-compatible client (``base_url`` + ``model=SERVED_MODEL_NAME``).

Deploy (weights are downloaded into the ``helios-hf-cache`` Volume, so run the
smoke test first to warm the cache):

    uv run modal deploy modal_app/vllm_server.py

The deploy output prints the base URL (``...modal.run``); set it as
``HELIOS_VLM_URL`` in your local environment. Stop it when you are done:

    uv run modal app stop helios

Billing notes: the L4 container starts on the first request of a session,
serves requests, then stays up for SCALEDOWN_SECONDS after the last one. Do not
leave it running while you are not evaluating.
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
    max_containers=1,  # one replica: $0.74/GPU-hr max, scale-to-zero otherwise
    scaledown_window=SCALEDOWN_SECONDS,
    timeout=20 * 60,
)
@modal.concurrent(max_inputs=MAX_NUM_SEQS)  # vLLM batches concurrent HTTP requests internally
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
        "0.85",
        "--limit-mm-per-prompt",
        json.dumps(LIMIT_MM_PER_PROMPT),
        "--enforce-eager",  # faster cold starts, no torch.compile per container
        "--disable-log-requests",
    ]
    print("launching:", " ".join(cmd), flush=True)
    subprocess.Popen(cmd)
