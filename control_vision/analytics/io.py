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


def load_overlay(path: str | Path | None):
    """A cached OverlayTimeline, or None when it is missing, unreadable or not an overlay timeline (older or copied
    files), so callers score without tips instead of failing."""
    import pickle
    from .overlay import OverlayTimeline
    tl = load_or(path, pickle.load)
    return tl if isinstance(tl, OverlayTimeline) else None


def load_track_cache(path: str | Path | None):
    """A cached (MatchAnalyzer, size) pair, or None when it is missing, unreadable or the wrong shape."""
    import pickle
    from .engine import MatchAnalyzer
    obj = load_or(path, pickle.load)
    if (isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[0], MatchAnalyzer)
            and isinstance(obj[1], (tuple, list)) and len(obj[1]) == 2
            and all(isinstance(v, (int, float)) and v > 0 for v in obj[1])):
        return obj
    return None


def file_stamp(path: str | Path) -> str:
    """Size and nanosecond mtime: what a tag binds to (a rename keeps both, so a stamp taken before publishing still
    matches the published file)."""
    st = Path(path).stat()  # nanosecond mtime: a same-size rewrite within one second still changes it
    return f"{st.st_size} {st.st_mtime_ns}"


def tag_cache(path: str | Path, tag: str, stamp: str | None = None) -> None:
    """Record what made a cache (model, source clip, input file version) in `<cache>.tag`, bound to this exact file
    (its size and mtime): a cache replaced after tagging no longer matches the tag, whatever its name."""
    path = Path(path)
    # `stamp` from the writer (write_atomic's return value) binds the tag to the bytes that writer published, so a
    # file another writer swapped in before this call does not inherit the tag; without one, the current file's
    body = f"{tag}\n{stamp or file_stamp(path)}"
    write_atomic(path.with_name(path.name + ".tag"), lambda f: f.write(body))


def cache_tagged(path: str | Path, tag: str, legacy: str | None = None) -> bool:
    """False when `path` exists but was made from something other than `tag`. An untagged cache is taken to be
    `legacy` when given (and tagged so), else treated as unknown and rejected."""
    path = Path(path)
    if not path.exists():
        return True
    t = path.with_name(path.name + ".tag")
    try:
        if not t.exists():
            if legacy is None:
                return False
            tag_cache(path, legacy)
        lines = t.read_text(encoding="utf-8").splitlines()
        if not lines or lines[0].strip() != tag:
            return False
        # a stamp that no longer matches: the cache was replaced after it was tagged (e.g. by another writer between
        # its cache and tag writes), so this tag does not describe it. Tags written before stamping have no stamp.
        return len(lines) < 2 or lines[1].strip() == file_stamp(path)
    except (OSError, UnicodeError):  # unreadable tag: treat as a mismatch so the cache is rebuilt
        return False


def single_instance(path: str | Path):
    """Hold an exclusive lock on `path` for the life of the process (keep the returned handle); None when another
    live process holds it. The OS drops the lock when the holder exits, so a killed run never leaves it stale."""
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def file_digest(path: str | Path, n: int = 16) -> str:
    """First `n` hex digits of the file's SHA-256: names a weights file by content, so a file replaced in place under
    the same name is told apart (and a byte-identical re-copy is not)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def restore_stranded(dst: str | Path) -> None:
    """If a swap was interrupted after moving `dst` aside to <dst>.old, put it back."""
    dst = Path(dst)
    old = dst.with_name(dst.name + ".old")
    if old.exists() and not dst.exists():
        try:
            old.rename(dst)
        except OSError:
            if not dst.exists():  # another process restoring the same copy got there first: fine; else a real error
                raise


def _clear(p: Path) -> None:
    """Remove `p` if present: a directory tree, or a symlink/file (rmtree cannot remove those)."""
    import shutil
    if p.is_symlink() or p.is_file():
        p.unlink(missing_ok=True)
    else:
        shutil.rmtree(p, ignore_errors=True)


class SwapBusy(OSError):
    """Another process holds this directory's swap lock (the only lock failure worth waiting out)."""


def _swap_lock(dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    lock = single_instance(dst.parent / f".{dst.name}.swap.lock")  # a permission or path error raises as itself
    if lock is None:  # two swaps of one dst would share <dst>.old and could lose the live copy
        raise SwapBusy(f"another swap of {dst} is in progress")
    return lock


def hold_swap_locks(dsts, wait_s: float = 120.0) -> list:
    """For readers: take the swap lock of each directory in `dsts`, waiting up to `wait_s` for a swap in progress to
    finish. A directory swap cannot be atomic (dst is moved aside, then new moved in), so a reader holding these
    sees the old or the new copy, never the gap. Keep the returned handles for as long as the reads last."""
    import time
    held, deadline = [], time.time() + wait_s
    for d in dict.fromkeys(Path(x).resolve() for x in dsts):  # once each: a second lock on one dir would block itself
        while True:
            try:
                held.append(_swap_lock(d))
                break
            except SwapBusy:
                if time.time() > deadline:
                    for h in held:
                        h.close()
                    raise OSError(f"{d} is being swapped; try again")
                time.sleep(1.0)
        restore_stranded(d)  # a copy a killed swap left aside is back before reading
    return held


def swap_dir(new: str | Path, dst: str | Path) -> None:
    """Replace directory `dst` with `new`. The previous copy waits at <dst>.old until `new` is in place, and
    restore_stranded() recovers it if the process dies in between. One swap per `dst` at a time (a lock file);
    readers that must not see the gap hold the same lock (hold_swap_locks)."""
    lock = _swap_lock(Path(dst))
    try:
        _swap_dir(Path(new), Path(dst))
    finally:
        lock.close()


def _swap_dir(new: Path, dst: Path) -> None:
    import shutil
    old = dst.with_name(dst.name + ".old")
    restore_stranded(dst)
    _clear(old)
    if old.exists() or old.is_symlink():
        raise OSError(f"cannot clear {old}")
    if dst.exists():
        dst.rename(old)
    try:
        new.rename(dst)
    except OSError:
        restore_stranded(dst)  # the previous copy goes back before the error surfaces
        raise
    _clear(old)
    if old.exists() or old.is_symlink():  # the swap itself succeeded; the next one retries and fails loudly if stuck
        import sys
        print(f"warning: {dst} swapped in, but {old} could not be removed", file=sys.stderr)


def extract_tar_swap(data: bytes, dst: str | Path) -> None:
    """Extract a tar stream beside `dst` and swap it in only when extraction succeeded. Raises on failure, leaving
    the previous `dst` in place. A copy stranded at <dst>.old by an interrupted earlier swap is restored first."""
    import shutil
    import subprocess
    import tempfile
    dst = Path(dst)
    lock = _swap_lock(dst)
    try:
        restore_stranded(dst)
        # a staging folder of its own: an overlapping run can never extract into (or delete) this one's
        new = Path(tempfile.mkdtemp(prefix=dst.name + ".new.", dir=dst.parent))
        try:
            x = subprocess.run(["tar", "xf", "-", "-C", str(new)], input=data)
            if x.returncode != 0:
                raise OSError(f"tar exit {x.returncode}")
            if not any(p.is_file() for p in new.rglob("*")):  # no files (none, or only empty folders): not a copy
                raise OSError("tar stream had no files; previous copy kept")
            _swap_dir(new, dst)
        finally:
            shutil.rmtree(new, ignore_errors=True)  # gone after a swap; leftover staging after any failure
    finally:
        lock.close()


def remove_swapped(dst: str | Path) -> None:
    """Remove a swapped-in copy (and any copy stranded beside it) under its swap lock, so a reader holding that lock
    keeps the whole copy until it is done."""
    dst = Path(dst)
    lock = _swap_lock(dst)
    try:
        for p in (dst, dst.with_name(dst.name + ".old")):
            _clear(p)
            if p.exists() or p.is_symlink():  # a locked file kept it: the stale copy is still live
                raise OSError(f"cannot remove {p}")
    finally:
        lock.close()


def write_atomic(path: str | Path, dump: Callable[[Any], None], mode: str = "w") -> str:
    """Call dump(file) on a temp file next to `path`, then rename it into place. A kill or a full disk mid-write
    leaves only the temp file, never a truncated `path`. Each write has its own temp file, so two writers of the same
    path never share one (the last rename wins, whole)."""
    import tempfile
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, mode) as f:
            dump(f)
            f.flush()
            os.fsync(f.fileno())  # a power cut after the rename must not publish an empty file
        stamp = file_stamp(tmp)  # of exactly these bytes, before anyone else can replace `path`
        os.replace(tmp, path)
        if os.name != "nt":  # make the rename itself durable; the file is published either way
            try:
                dfd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError as exc:
                import sys
                print(f"warning: {path.parent} not synced after publishing {path.name}: {exc}", file=sys.stderr)
        return stamp
    finally:
        if tmp.exists():
            tmp.unlink()


# A site answering a download with a bot check or a rate limit. The block passes after a while; failing on it would
# mark every queued match as failed in a few minutes (derek, 2026-11-30: 1832 failures before anyone looked).
BLOCKED_MARKERS = ("confirm you", "not a bot", "HTTP Error 429", "Too Many Requests")
BLOCKED_WAITS_S = (600, 1200, 2400, 3600, 3600, 3600)


def run_unblocked(cmd: list, *, run: Callable = None, sleep: Callable = None, waits=BLOCKED_WAITS_S,
                  log: Callable = print, **kw):
    """Run a download command. When it fails because the site is blocking downloads (a bot check or a rate limit),
    wait each of `waits` seconds in turn and try again, so a temporary block pauses the worker instead of failing
    every match behind it. Any other failure, or a block that outlasts every wait, raises CalledProcessError with the
    command's stderr."""
    import subprocess
    import time
    run = run or subprocess.run
    sleep = sleep or time.sleep
    for wait in (*waits, None):
        p = run(cmd, capture_output=True, text=True, **kw)
        if p.returncode == 0:
            return p
        err = p.stderr or ""
        if wait is None or not any(m in err for m in BLOCKED_MARKERS):
            raise subprocess.CalledProcessError(p.returncode, cmd, p.stdout, err)
        last = err.strip().splitlines()[-1][:160] if err.strip() else "no message"
        log(f"downloads blocked ({last}); trying again in {wait // 60} min", flush=True)
        sleep(wait)


def free_gb(path: str | Path) -> float:
    """Free space on the disk holding `path`, in GB."""
    import shutil
    return shutil.disk_usage(path).free / 1e9
