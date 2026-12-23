"""Local configuration. Modal-side settings live in modal_app/common.py."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
SAMPLES_DIR = ASSETS_DIR / "samples"
ENV_FILE = ROOT / ".env"

BUDGET_USD = float(os.environ.get("HELIOS_BUDGET_USD", "13.0"))
COST_LEDGER = Path(os.environ.get("HELIOS_LEDGER", str(RESULTS_DIR / "cost_ledger.jsonl")))

# Modal list prices, USD per GPU-second (https://modal.com/pricing, 2026-12-22).
GPU_USD_PER_SECOND: dict[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "RTX-PRO-6000": 0.000942,
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081,
    "B300": 0.002497,
}

# Roboflow Serverless hosted VLM (https://docs.roboflow.com/models/supported-models/qwen3-vl).
ROBOFLOW_BASE_URL = os.environ.get("HELIOS_ROBOFLOW_BASE_URL", "https://serverless.roboflow.com")
ROBOFLOW_VLM_MODEL = os.environ.get("HELIOS_ROBOFLOW_MODEL", "qwen3vl-2b-instruct")

# Roboflow list prices, checked 2026-12-22:
# - VLMs bill 1 credit per 500 execution seconds (docs: serverless-api/model-pricing).
# - Prepaid credits start at $4; free tier is 10 credits/month, $0, no card (roboflow.com/pricing).
# Free-tier credits are valued at the prepaid replacement price for budget accounting.
ROBOFLOW_EXECUTION_SECONDS_PER_CREDIT = 500.0
ROBOFLOW_CREDITS_PER_EXECUTION_SECOND = 1.0 / ROBOFLOW_EXECUTION_SECONDS_PER_CREDIT
ROBOFLOW_CREDIT_USD = 4.0
ROBOFLOW_FREE_CREDITS_PER_MONTH = 10.0

# Output token budgets. Roboflow Hosted VLMs bill by execution seconds (not tokens), so raising
# `max_new_tokens` never costs extra credits — it only lengthens execution when the model actually
# emits more text. Gemini controller output tokens are metered (free tier $0); 1024 leaves room for
# long freeform final answers.
VLM_MAX_NEW_TOKENS = 512
CONTROLLER_MAX_OUTPUT_TOKENS = 1024

# Google AI Studio (Gemini Developer API) controller LLM.
GEMINI_BASE_URL = os.environ.get(
    "HELIOS_GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"
)
GEMINI_MODEL = os.environ.get("HELIOS_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_THINKING_LEVEL = os.environ.get("HELIOS_GEMINI_THINKING_LEVEL", "minimal")

# Paid-tier list prices in USD per 1M tokens: (input, output incl. thinking tokens).
# https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-22). The free tier is $0 for
# these models; usd in the ledger values tokens at the paid list price.
GEMINI_PRICING_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}
GEMINI_FREE_TIER_MODELS = frozenset(GEMINI_PRICING_USD_PER_MILLION)


def load_env(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from .env into os.environ; existing variables win."""
    env_path = ENV_FILE if path is None else Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
