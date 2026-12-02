"""Find the detection models on this computer, so a fresh start can analyse without choosing a file first.

Order, first found wins (docs/USER_GUIDE.md "Analyse a video"):

1. ``CONTROL_VISION_MODEL`` (ball and robot model) and ``CONTROL_VISION_CELL_MODEL`` (made-or-missed model);
2. the model the user chose (Analysis settings), when the file is still there;
3. any ``.pt`` in the app's models folder, ``%LOCALAPPDATA%/Control Vision/models`` (a name with "cell" in it is
   the made-or-missed model, any other the ball and robot model; newest first);
4. developer checkouts: the highest-version ``detector-v4/runs-v*/**/weights/best.pt`` in a folder above the app's
   code, and ``cell_runs/cells-v1/weights/best.pt`` under the analytics root (``analytics-v1``).

With nothing found, Analyse video offers to download the published models (``config/model_download.json``: the
v0.5.0 release files, their sizes and sha256) into the models folder, only after the user presses Download.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

MODEL_ENV = "CONTROL_VISION_MODEL"
MODELS_DIR_ENV = "CONTROL_VISION_MODELS_DIR"   # tests and portable installs: a models folder of their own
CELL_MODEL_ENV = "CONTROL_VISION_CELL_MODEL"
FIELD_MODEL_ENV = "CONTROL_VISION_FIELD_MODEL"   # the field-corner model (analytics/field_model.py)
FIELD_MODEL_TAG = "field"   # a .pt in the models folder with this in its name is the field model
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
    # The field model (FIELD_MODEL_TAG in its name) is neither of these.
    files = [p for p in files if FIELD_MODEL_TAG not in p.name.casefold()]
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


def find_field_model(*, start: Path | None = None) -> str:
    """The field-corner model: ``CONTROL_VISION_FIELD_MODEL``, else the newest ``*field*.pt`` in the models folder,
    else (developer checkouts) the newest ``detector-v4/field/release/*.pt`` above the code; "" when there is none.
    Under the unittest runner the checkout is searched only with an explicit ``start``."""
    env = os.environ.get(FIELD_MODEL_ENV, "")
    if _is_file(env):
        return env
    try:
        found = sorted((p for p in models_dir().glob("*.pt") if FIELD_MODEL_TAG in p.name.casefold() and p.is_file()),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        found = []
    if found:
        return str(found[0])
    if start is None and _under_tests():
        return ""
    for folder in [start or Path(__file__).resolve().parent, *(start or Path(__file__).resolve()).parents][
            :SEARCH_LEVELS]:
        release = folder / "detector-v4" / "field" / "release"
        try:
            weights = sorted((p for p in release.glob("*.pt") if p.is_file()), key=lambda p: p.stat().st_mtime,
                             reverse=True)
        except OSError:
            continue
        if weights:
            return str(weights[0])
    return ""


def field_model_download(manifest: dict | None = None) -> dict | None:
    """The published field model's manifest entry (URL, size, sha256), or None while it is not published."""
    manifest = download_manifest() if manifest is None else manifest
    entry = manifest.get("field_model") or {}
    return entry if manifest.get("enabled") and entry.get("url") and entry.get("sha256") else None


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


# ------------------------------------------------------------------ downloading the published models
class DownloadCancelled(Exception):
    pass


def download_manifest() -> dict:
    """``config/model_download.json``: the published models (URL, size, sha256, file name) for "Download"."""
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def download_available(manifest: dict | None = None) -> bool:
    """Whether the app may offer "Download": ``enabled`` and a URL and sha256 for the ball and robot model."""
    manifest = download_manifest() if manifest is None else manifest
    entry = manifest.get("detector") or {}
    return bool(manifest.get("enabled") and entry.get("url") and entry.get("sha256"))


def download_plan(found: FoundModels, manifest: dict | None = None) -> list[tuple[str, dict]]:
    """The models still to download as (settings key, manifest entry): the ones not found on this computer."""
    manifest = download_manifest() if manifest is None else manifest
    if not download_available(manifest):
        return []
    plan = []
    for key, have in (("detector", found.detector), ("cell_model", found.cell_model)):
        entry = manifest.get(key) or {}
        if not have and entry.get("url") and entry.get("sha256"):
            plan.append((key, entry))
    return plan


def plan_size(plan: list[tuple[str, dict]]) -> int:
    return sum(int(entry.get("size") or 0) for _, entry in plan)


def download_file(entry: dict, folder: Path | None = None, *, progress=None, cancelled=None, opener=None,
                  chunk: int = 1 << 16) -> Path:
    """Download one published model into the models folder and check its sha256. A mismatch, an error or a cancel
    deletes the partial file (``DownloadCancelled`` for a cancel). ``progress(done, total)`` reports bytes;
    ``opener(url)`` (tests) returns a file-like response instead of the network."""
    folder = folder or models_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (entry.get("file") or Path(entry["url"]).name)
    partial = target.with_name(target.name + ".part")
    total = int(entry.get("size") or 0)
    digest = hashlib.sha256()
    done = 0
    if opener is None:
        import urllib.request

        def opener(url):
            request = urllib.request.Request(url, headers={"User-Agent": "ControlVision"})
            return urllib.request.urlopen(request, timeout=60)
    try:
        with opener(entry["url"]) as response, open(partial, "wb") as out:
            while True:
                if cancelled is not None and cancelled():
                    raise DownloadCancelled("The download was cancelled.")
                block = response.read(chunk)
                if not block:
                    break
                out.write(block)
                digest.update(block)
                done += len(block)
                if progress is not None:
                    progress(done, total)
        if digest.hexdigest() != str(entry["sha256"]).lower():
            raise ValueError(f"The downloaded {target.name} did not match its checksum, so it was deleted. "
                             "Try again, or choose your own model file.")
        if total and done != total:
            raise ValueError(f"The downloaded {target.name} is incomplete, so it was deleted. Try again.")
        partial.replace(target)
        return target
    except BaseException:
        try:
            partial.unlink()
        except OSError:
            pass
        raise


class ModelDownloadWorker(QObject):
    """Downloads the planned models off the UI thread: ``progress(done, total)`` in bytes over all files, then
    ``done({key: path})`` or ``failed(message)`` (a cancel says so)."""

    progress = Signal(object, object)
    done = Signal(dict)
    failed = Signal(str)

    def __init__(self, plan: list[tuple[str, dict]], folder: Path | None = None, opener=None):
        super().__init__()
        self.plan = plan
        self.folder = folder
        self.opener = opener
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        total = plan_size(self.plan)
        before = 0
        paths = {}
        try:
            for key, entry in self.plan:
                path = download_file(entry, self.folder, opener=self.opener, cancelled=lambda: self.cancelled,
                                     progress=lambda done, _total, base=before: self.progress.emit(base + done, total))
                before += int(entry.get("size") or 0)
                paths[key] = str(path)
        except DownloadCancelled:
            self.failed.emit("The download was cancelled.")
            return
        except ValueError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # no connection, a refused request, a full disk
            self.failed.emit(f"The models could not be downloaded ({exc}). Check the internet connection and try "
                             "again, or choose your own model file.")
            return
        self.done.emit(paths)
