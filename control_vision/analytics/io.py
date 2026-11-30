"""Crash-safe file writes for caches that are later trusted because they exist."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable


def load_or(path: str | Path | None, loader: Callable[[Any], Any], default: Any = None, mode: str = "rb") -> Any:
    """loader(file) for an existing, readable cache; `default` for a missing, truncated or otherwise unreadable one
    (a partial sync or a killed run), so one bad file costs one match, not a whole batch."""
    if not path or not Path(path).exists():
        return default
    try:
        with open(path, mode) as f:
            return loader(f)
    except Exception:
        return default


def write_atomic(path: str | Path, dump: Callable[[Any], None], mode: str = "w") -> None:
    """Call dump(file) on a temp file next to `path`, then rename it into place. A kill or a full disk mid-write
    leaves only the temp file, never a truncated `path`."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, mode) as f:
            dump(f)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
