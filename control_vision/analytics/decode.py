"""Faster decoding for AV1 video: frames piped from FFmpeg instead of read with OpenCV.

Most match videos downloaded from YouTube are AV1. OpenCV decodes AV1 with a slow software decoder (about 15 ms a
1080p frame on a laptop, slower than the detector), while FFmpeg itself uses the graphics card's AV1 decoder when
there is one (`-hwaccel auto`) and a faster software path when not (about 5 and 10 ms a frame). Other codecs (H.264,
the usual camera and stream format) decode fast enough in OpenCV and keep that path.

`iter_frames_ffmpeg` yields the same (index, t, bgr) as `detect.iter_frames`: frame indices counted from the start,
t = index / fps, every `stride`-th frame. It is only used for plain files (no rotation flag), and `frames` falls back
to OpenCV whenever FFmpeg is missing or produces nothing, so a video that worked before still works.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

DECODER_ENV = "CONTROL_VISION_DECODER"   # "opencv": never use the FFmpeg pipe (troubleshooting)
PIPE_CODECS = {"av01"}                   # fourcc (lower case) decoded through FFmpeg


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError):
        return None


def pipe_decoder(video: str | Path) -> str | None:
    """The FFmpeg executable to decode this file with, or None to use OpenCV."""
    if os.environ.get(DECODER_ENV, "").lower() == "opencv" or str(video).isdigit():
        return None
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return None
        code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0).to_bytes(4, "little").decode("ascii", "replace").lower()
        rotated = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360 != 0
    finally:
        cap.release()
    if code not in PIPE_CODECS or rotated:  # a rotation flag: OpenCV's handling of it stays the reference
        return None
    return find_ffmpeg()


def iter_frames_ffmpeg(video: str | Path, ffmpeg: str, fps: float, size: tuple[int, int], total: int,
                       stride: int = 1, start_s: float = 0.0, end_s: float | None = None):
    """Yield (index, t, bgr) like `detect.iter_frames`, decoded by FFmpeg. OSError("no frames decoded ...") when
    nothing comes out, OSError("decoding stopped at frame i of n ...") when the file ends well short of its length."""
    w, h = size
    stride = max(1, int(stride))
    first = int(round(max(0.0, start_s) * fps))
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-hwaccel", "auto", "-noautorotate"]
    if start_s:
        cmd += ["-ss", f"{first / fps:.6f}"]
    cmd += ["-i", str(video)]
    if end_s is not None:
        cmd += ["-t", f"{max(0.0, end_s - first / fps) + 2.0 / fps:.6f}"]
    cmd += ["-map", "0:v:0", "-an", "-sn", "-dn"]
    # OpenCV converts to BGR with the BT.601 matrix whatever the file says; the same here gives the same pixels
    # (checked: mean difference 0.00 on a BT.709-tagged AV1 stream, 1.5 levels with FFmpeg's own choice)
    vf = "scale=in_color_matrix=bt601"
    if stride > 1:
        vf = f"select=not(mod(n\\,{stride}))," + vf
    cmd += ["-vf", vf]
    cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            bufsize=0, creationflags=flags)
    n, k, reached_end = w * h * 3, 0, False
    try:
        while True:
            frame = np.empty((h, w, 3), np.uint8)
            view, got = memoryview(frame).cast("B"), 0
            while got < n:
                r = proc.stdout.readinto(view[got:])
                if not r:
                    break
                got += r
            if got < n:
                break
            idx = first + k * stride
            t = idx / fps
            if end_s is not None and t > end_s:
                reached_end = True
                break
            k += 1
            yield idx, t, frame
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
    if k == 0:
        raise OSError(f"no frames decoded from {video}")
    limit = total if end_s is None else min(total, int(end_s * fps))
    last = first + (k - 1) * stride
    if total and not reached_end and limit > first and last + stride < first + 0.9 * (limit - first):
        raise OSError(f"decoding stopped at frame {last + 1} of {limit} in {video}")
