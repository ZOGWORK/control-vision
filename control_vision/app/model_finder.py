"""Find the detection models on this computer, so a fresh start can analyse without choosing a file first.

Order, first found wins (docs/USER_GUIDE.md "Analyse a video"):

1. ``CONTROL_VISION_MODEL`` (ball and robot model) and ``CONTROL_VISION_CELL_MODEL`` (made-or-missed model);
2. the model the user chose (Analysis settings), when the file is still there;
3. any ``.pt`` in the app's models folder, ``%LOCALAPPDATA%/Control Vision/models`` (a name with "cell" in it is
   the made-or-missed model, any other the ball and robot model; newest first);
4. developer checkouts: the highest-version ``detector-v4/runs-v*/**/weights/best.pt`` in a folder above the app's
   code, and ``cell_runs/cells-v1/weights/best.pt`` under the analytics root (``analytics-v1``).

Nothing is downloaded. ``config/model_download.json`` is the hook for a later "Download model" button: its URL and
sha256 are empty and ``download_available()`` is False until the owner decides to publish the model.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

MODEL_ENV = "CONTROL_VISION_MODEL"
MODELS_DIR_ENV = "CONTROL_VISION_MODELS_DIR"   # tests and portable installs: a models folder of their own
CELL_MODEL_ENV = "CONTROL_VISION_CELL_MODEL"
MODELS_DIR_NAME = ("Control Vision", "models")
MANIFEST = Path(__file__).resolve().parent.parent / "config" / "model_download.json"
SEARCH_LEVELS = 8   # how many folders above the code a developer checkout's detector-v4 may sit

# Where each model came from, as shown on Analyse video.
ENV, CHOSEN, MODELS_FOLDER, CHECKOUT = "env", "chosen", "models folder", "checkout"


@dataclass
class FoundModels:
    detector: str = ""
    detector_source: str = ""
    cell_model: str = ""
    cell_source: str = ""


_TEST_MODELS: Path | None = None


def _under_tests() -> bool:
    from control_vision.app.library import _running_under_unittest
    return _running_under_unittest()


def models_dir() -> Path:
    """The app's models folder: %LOCALAPPDATA%/Control Vision/models (the home folder's AppData\\Local without it).
    ``CONTROL_VISION_MODELS_DIR`` overrides it; under the unittest runner it is an empty temporary folder, so tests
    never see (or fill) the real one."""
    global _TEST_MODELS
    override = os.environ.get(MODELS_DIR_ENV)
    if override:
        return Path(override)
    if _under_tests():
        if _TEST_MODELS is None:
            import tempfile
            _TEST_MODELS = Path(tempfile.mkdtemp(prefix="control-vision-test-models-"))
        return _TEST_MODELS
    base =os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base).joinpath(*MODELS_DIR_NAME)


def _is_file(path: str | os.PathLike | None) -> bool:
    try:
        return bool(path) and Path(path).is_file()
    except OSError:
        return False


def _folder_models(folder: Path) -> tuple[str, str]:
    """(ball and robot model, made-or-missed model) from a folder of .pt files, newest first; "" when none."""
    try:
        files = sorted((p for p in folder.glob("*.pt") if p.is_file()), key=lambda p: p.stat().st_mtime,
                       reverse=True)
    except OSError:
        return "", ""
    cells = [p for p in files if "cell" in p.name.casefold()]
    others = [p for p in files if p not in cells]
    return (str(others[0]) if others else ""), (str(cells[0]) if cells else "")


def _version(name: str) -> tuple[int, ...]:
    match = re.fullmatch(r"runs-v(\d+(?:\.\d+)*)", name)
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def checkout_detector(start: Path | None = None) -> str:
    """The highest-version ``detector-v4/runs-v*/**/weights/best.pt`` in a folder above ``start`` (newest file when a
    version has several runs); "" when there is none."""
    for folder in [start or Path(__file__).resolve().parent, *(start or Path(__file__).resolve()).parents][
            :SEARCH_LEVELS]:
        root = folder / "detector-v4"
        if not root.is_dir():
            continue
        try:
            runs = sorted((d for d in root.glob("runs-v*") if d.is_dir() and _version(d.name)),
                          key=lambda d: _version(d.name), reverse=True)
            for run in runs:
                weights = [p for p in run.glob("**/weights/best.pt") if p.is_file()]
                if weights:
                    return str(max(weights, key=lambda p: p.stat().st_mtime))
        except OSError:
            continue
    return ""


def checkout_cell_model(start: Path | None = None) -> str:
    """``cell_runs/cells-v1/weights/best.pt`` under the analytics root (``analytics-v1``, or a folder that has
    ``cell_runs`` itself) above ``start``; "" when there is none."""
    tail = Path("cell_runs") / "cells-v1" / "weights" / "best.pt"
    for folder in [start or Path(__file__).resolve().parent, *(start or Path(__file__).resolve()).parents][
            :SEARCH_LEVELS]:
        for candidate in (folder / "analytics-v1" / tail, folder / tail):
            if _is_file(candidate):
                return str(candidate)
    return ""


def find_models(chosen_detector: str = "", chosen_cell: str = "", *, start: Path | None = None) -> FoundModels:
    """The models to analyse with, and where each came from (see the module's order). Under the unittest runner the
    checkout search runs only with an explicit ``start``, so tests never pick up a developer's own weights."""
    found = FoundModels()
    search_checkout = start is not None or not _under_tests()
    folder_detector, folder_cell = _folder_models(models_dir())
    detector_steps = ((os.environ.get(MODEL_ENV, ""), ENV), (chosen_detector, CHOSEN),
                      (folder_detector, MODELS_FOLDER),
                      (lambda: checkout_detector(start) if search_checkout else "", CHECKOUT))
    cell_steps = ((os.environ.get(CELL_MODEL_ENV, ""), ENV), (chosen_cell, CHOSEN),
                  (folder_cell, MODELS_FOLDER),
                  (lambda: checkout_cell_model(start) if search_checkout else "", CHECKOUT))
    for steps, key in ((detector_steps, "detector"), (cell_steps, "cell")):
        for value, source in steps:
            path = value() if callable(value) else value
            if _is_file(path):
                if key == "detector":
                    found.detector, found.detector_source = str(path), source
                else:
                    found.cell_model, found.cell_source = str(path), source
                break
    # A chosen file that has gone, with nothing else found: kept, so the app can say it is missing.
    if not found.detector and chosen_detector:
        found.detector, found.detector_source = chosen_detector, CHOSEN
    if not found.cell_model and chosen_cell:
        found.cell_model, found.cell_source = chosen_cell, CHOSEN
    return found


def display_name(path: str) -> str:
    """A model's name for people: the training run's folder for ``…/<run>/weights/best.pt``, else the file name."""
    p = Path(path)
    if p.name in ("best.pt", "last.pt") and p.parent.name == "weights" and p.parent.parent.name:
        return p.parent.parent.name
    return p.name


def install_model(source: str | os.PathLike, folder: Path | None = None) -> Path:
    """Copy a chosen model file into the models folder so it is found next time; returns the copy. A file already
    in the folder, or the same file copied before, is not copied again. A ``best.pt`` is named after its run."""
    source = Path(source)
    folder = folder or models_dir()
    if source.resolve().parent == folder.resolve():
        return source
    folder.mkdir(parents=True, exist_ok=True)
    name = display_name(str(source))
    name = name if name.endswith(".pt") else f"{name}.pt"
    target = folder / name
    number = 2
    while target.exists():
        if target.stat().st_size == source.stat().st_size and _sha256(target) == _sha256(source):
            return target
        target = folder / f"{Path(name).stem}-{number}.pt"
        number += 1
    shutil.copy2(source, target)
    return target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ the "Download model" hook (switched off)
def download_manifest() -> dict:
    """``config/model_download.json``: what a "Download model" button would fetch. Empty until published."""
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def download_available(manifest: dict | None = None) -> bool:
    """Whether the app may offer "Download model": only with ``enabled`` true and a URL and sha256 for the ball and
    robot model. False today: publishing the model is the owner's decision."""
    manifest = download_manifest() if manifest is None else manifest
    entry = manifest.get("detector") or {}
    return bool(manifest.get("enabled") and entry.get("url") and entry.get("sha256"))


def download_model(manifest: dict | None = None, folder: Path | None = None) -> Path:  # pragma: no cover (off)
    """Download the ball and robot model into the models folder and check its sha256. Not reachable from the app
    until ``download_available()`` is True (see the module docstring)."""
    manifest = download_manifest() if manifest is None else manifest
    if not download_available(manifest):
        raise RuntimeError("Downloading the model is not available in this build.")
    import urllib.request
    entry = manifest["detector"]
    folder = folder or models_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (entry.get("file") or "biobuzz-detector.pt")
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(entry["url"], timeout=60) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out)
    if _sha256(partial) != entry["sha256"].lower():
        partial.unlink(missing_ok=True)
        raise RuntimeError("The downloaded model did not match its checksum and was removed.")
    partial.replace(target)
    return target
