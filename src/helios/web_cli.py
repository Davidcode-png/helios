"""Console-script shim that launches the FastAPI backend living in ``backend/src``.

The backend uses absolute ``src.*`` imports and lives outside the installable ``helios`` package.
Console scripts start with the ``Scripts`` directory on ``sys.path``, so this shim puts the repo's
``backend`` directory first before delegating to ``src.cli.server:main``.
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"


def main(argv: list[str] | None = None) -> None:
    """Make ``backend/src`` importable as ``src`` and run the server CLI."""
    backend = str(BACKEND_DIR)
    if backend not in sys.path:
        sys.path.insert(0, backend)
    from src.cli.server import main as server_main

    server_main(argv)
