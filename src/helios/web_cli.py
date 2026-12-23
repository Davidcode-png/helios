"""Console-script shim that launches the FastAPI app in the repo's ``src`` package.

The web backend uses absolute ``src.*`` imports and lives alongside the installable ``helios``
package under ``src/core``, ``src/domain``, ``src/cli`` and ``src/main.py``. Console scripts start
with the ``Scripts`` directory on ``sys.path``, so this shim puts the repo root first before
delegating to ``src.cli.server:main``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> None:
    """Make the repo root importable as ``src`` and run the server CLI."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.cli.server import main as server_main

    server_main(argv)
