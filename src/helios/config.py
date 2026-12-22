"""Local configuration. Modal-side settings live in modal_app/common.py."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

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
