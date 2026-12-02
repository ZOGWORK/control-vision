"""Download an uploaded video from a link (YouTube and the other sites yt-dlp reads), for Analyse video.

Uses yt-dlp's Python API (`yt_dlp.YoutubeDL` with a progress hook) in a worker thread. Livestreams are refused: only
ordinary uploaded videos are wanted. Errors come back as one plain sentence (`DownloadError`).
"""
from __future__ import annotations

import errno
import re
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from PySide6.QtCore import QObject, Signal

# Best video up to 1080p, MP4 first so most downloads need no re-encode; audio is merged in by FFmpeg.
FORMAT = ("bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/"
          "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b")
LIVE_STATES = {"is_live", "is_upcoming", "post_live"}

MSG_LIVE = ("That link is a livestream. Live videos can't be downloaded here: once the stream has ended and been "
            "uploaded as a video, paste that video's link.")
MSG_PLAYLIST = "That link is a playlist or a channel. Paste the link of one video."
MSG_PRIVATE = "That video is private, removed or not available in this country. Check the link."
MSG_BOT = ("YouTube is asking to confirm this computer isn't a bot, so it refused the download. Try again later, or "
           "download the video yourself and use Choose video.")
MSG_NETWORK = "The video could not be reached. Check the internet connection and try again."
MSG_DISK = "There is no space left on the disk for this video. Free some space and try again."
MSG_UNSUPPORTED = "That link isn't a video this app can download. Check it, or download the video yourself."
MSG_AGE = ("That video needs a signed-in account (age or members only). Download it yourself and use Choose "
           "video.")


class DownloadError(Exception):
    """A download that failed, with the reason in plain words for the user."""


def validate_url(text: str) -> str:
    """The link, trimmed, or ValueError with a plain message."""
    url = (text or "").strip()
    if not url:
        raise ValueError("Paste a video link first.")
    if not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url if re.match(r"^[\w.-]+\.[a-z]{2,}/", url, re.IGNORECASE) else url
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or "." not in parsed.netloc:
        raise ValueError("That doesn't look like a video link. It should start with https://")
    return url


def friendly_error(exc: BaseException) -> str:
    """One sentence for the user from a yt-dlp or OS error."""
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return MSG_DISK
    text = str(exc)
    low = text.lower()
    if "not a bot" in low or "sign in to confirm" in low:
        return MSG_BOT
    if "no space left" in low or "errno 28" in low or "disk full" in low:
        return MSG_DISK
    if ("is live" in low or "live event" in low or "premieres in" in low or "is_live" in low
            or "this live stream" in low):
        return MSG_LIVE
    if "age" in low and ("confirm your age" in low or "age-restricted" in low) or "members-only" in low \
            or "join this channel" in low:
        return MSG_AGE
    if ("private video" in low or "video unavailable" in low or "has been removed" in low or "not available" in low
            or "does not exist" in low or "http error 404" in low or "account associated" in low
            or "terminated" in low):
        return MSG_PRIVATE
    if ("getaddrinfo" in low or "failed to resolve" in low or "name or service not known" in low
            or "timed out" in low or "connection" in low or "network is unreachable" in low
            or "unable to download webpage" in low or "unable to download api page" in low
            or "urlopen error" in low or "ssl" in low or "eof occurred" in low):
        return MSG_NETWORK
    if "unsupported url" in low or "no video formats" in low or "is not a valid url" in low:
        return MSG_UNSUPPORTED
    first = text.splitlines()[0] if text else type(exc).__name__
    first = re.sub(r"^ERROR:\s*", "", first)
    return f"The download failed: {first}"


def _size(n: float | None) -> str:
    if not n:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def progress_text(d: dict) -> tuple[float | None, str]:
    """(fraction or None, "42% · 3.1 MB/s · about 12 s left") from a yt-dlp progress dict."""
    done = d.get("downloaded_bytes") or 0
    total = d.get("total_bytes") or d.get("total_bytes_estimate")
    frac = min(1.0, done / total) if total else None
    parts = [f"{round(100 * frac)}%" if frac is not None else _size(done)]
    if d.get("speed"):
        parts.append(f"{_size(d['speed'])}/s")
    eta = d.get("eta")
    if eta is not None:
        eta = int(eta)
        parts.append(f"about {eta // 60} min {eta % 60} s left" if eta >= 60 else f"about {eta} s left")
    return frac, " · ".join(p for p in parts if p)


class _QuietLogger:
    """yt-dlp's messages go nowhere: errors reach the user through DownloadError, in plain words."""

    def debug(self, msg):
        pass

    info = warning = error = debug


def _youtube_dl_class():
    from yt_dlp import YoutubeDL
    return YoutubeDL


def download_video(url: str, folder: str | Path, *, ffmpeg: str | None = None,
                   progress: Callable[[float | None, str], None] | None = None,
                   cancelled: Callable[[], bool] | None = None, ydl_class=None) -> dict:
    """Download one uploaded video into `folder`. Returns {path, title, uploader, url, id, duration}.
    Raises DownloadError (plain message) or InterruptedError (cancelled)."""
    folder = Path(folder)
    stop = cancelled or (lambda: False)
    report = progress or (lambda frac, text: None)
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DownloadError(friendly_error(exc)) from exc

    def hook(d: dict) -> None:
        if stop():
            raise InterruptedError("download cancelled")
        if d.get("status") == "downloading":
            report(*progress_text(d))
        elif d.get("status") == "finished":
            report(1.0, "Finishing")

    opts = {"format": FORMAT, "merge_output_format": "mp4", "noplaylist": True, "quiet": True, "no_warnings": True,
            "noprogress": True, "windowsfilenames": True, "outtmpl": str(folder / "%(title).80B [%(id)s].%(ext)s"),
            "progress_hooks": [hook], "retries": 3, "logger": _QuietLogger()}
    if ffmpeg:
        opts["ffmpeg_location"] = ffmpeg
    YoutubeDL = ydl_class or _youtube_dl_class()
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                raise DownloadError(MSG_UNSUPPORTED)
            if info.get("_type") in ("playlist", "multi_video") or info.get("entries") is not None:
                raise DownloadError(MSG_PLAYLIST)
            if info.get("is_live") or info.get("live_status") in LIVE_STATES:
                raise DownloadError(MSG_LIVE)
            if stop():
                raise InterruptedError("download cancelled")
            info = ydl.process_ie_result(info, download=True) or info
            files = [r.get("filepath") for r in info.get("requested_downloads") or [] if r.get("filepath")]
            path = Path(files[0]) if files else Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    except (DownloadError, InterruptedError):
        raise
    except BaseException as exc:  # yt-dlp wraps hook exceptions and network errors in its own DownloadError
        if stop():
            raise InterruptedError("download cancelled") from exc
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise DownloadError(friendly_error(exc)) from exc
    if not path.is_file():
        raise DownloadError("The download finished but the video file is missing. Try again.")
    return {"path": path, "title": info.get("title"), "uploader": info.get("uploader") or info.get("channel"),
            "url": info.get("webpage_url") or url, "id": info.get("id"), "duration": info.get("duration")}


class DownloadWorker(QObject):
    progress = Signal(object, str)   # fraction (or None) and "42% · 3.1 MB/s · about 12 s left"
    done = Signal(object)            # download_video's dict
    failed = Signal(str)

    def __init__(self, url: str, folder: Path, ffmpeg: str | None = None, ydl_class=None):
        super().__init__()
        self.url, self.folder, self.ffmpeg, self.ydl_class = url, Path(folder), ffmpeg, ydl_class
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        try:
            info = download_video(self.url, self.folder, ffmpeg=self.ffmpeg, ydl_class=self.ydl_class,
                                  progress=lambda frac, text: self.progress.emit(frac, text),
                                  cancelled=lambda: self.cancelled)
        except InterruptedError:
            self.failed.emit("Download cancelled.")
            return
        except DownloadError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # anything unexpected still reaches the user
            self.failed.emit(f"The download failed: {exc}")
            return
        self.done.emit(info)
