"""Local configuration for Helios.

Modal-specific settings (model id, revision, GPU type, volumes) live in
``modal_app/common.py`` because they are evaluated inside the remote containers.
This module only holds things the local client, evaluation harness and cost
ledger need.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

# --- Budget -----------------------------------------------------------------
# Hard cap for this test project: $12-14 of Modal credit. The ledger is the
# source of truth; see `uv run helios-cost`.
BUDGET_USD = float(os.environ.get("HELIOS_BUDGET_USD", "13.0"))

COST_LEDGER = Path(os.environ.get("HELIOS_LEDGER", str(RESULTS_DIR / "cost_ledger.jsonl")))

# --- Modal list prices ------------------------------------------------------
# USD per GPU-second, from https://modal.com/pricing (checked 2026-12-22).
# Billing starts at container load time and runs until the container shuts
# down, including the scaledown window (default 60 s) after the last input.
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
