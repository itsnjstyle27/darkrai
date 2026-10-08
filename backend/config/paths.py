"""Single source of truth for runtime file locations.

Every mutable artifact (database, memory, replay, reliability profiles,
snapshots) lives under ``DARKRAI_DATA_DIR``. Paths are absolute so the API
behaves the same no matter which directory uvicorn is started from, and tests
can point the whole runtime at a temporary directory with one variable.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    configured = os.getenv("DARKRAI_DATA_DIR")
    root = Path(configured) if configured else PROJECT_ROOT / "data"
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    root.mkdir(parents=True, exist_ok=True)
    return root


def data_path(*parts: str) -> str:
    return str(data_dir().joinpath(*parts))
