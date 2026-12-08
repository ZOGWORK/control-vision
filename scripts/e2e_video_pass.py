"""The end-to-end video pass (docs/E2E_VIDEO_PASS.md): odd inputs through the real app, offscreen, real models.

    python scripts/e2e_video_pass.py make SOURCE.mp4 MEDIA_DIR      # derive the input variants with FFmpeg
    python scripts/e2e_video_pass.py run VIDEO WORK_DIR [--speed S] [--timeout SECONDS]  # one input through the app; prints one JSON line
    python scripts/e2e_video_pass.py run URL WORK_DIR                # a pasted link: the app downloads it, then analyses
    python scripts/e2e_video_pass.py all MEDIA_DIR WORK_DIR          # every file in MEDIA_DIR, one process each

`run` drives the window as a person would: Home -> Analyse a video -> choose the file -> Analyse (right away, while the
field finder runs) -> results saved -> the project closed and opened again in a new window -> the analysis and the
field corners still there. Modal dialogs are recorded instead of shown. The models are the ones the app finds itself
(app/model_finder.py), or CONTROL_VISION_MODEL / CONTROL_VISION_CELL_MODEL / CONTROL_VISION_FIELD_MODEL.

Media stays outside the repository. Only a URL input downloads anything, through the app's own Download and analyse.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# name -> FFmpeg arguments after "-i SOURCE" (the source is a 30 s 1080p60 H.264 cut made first as seg30.mp4)
VARIANTS = {
    "seg30_h264.mov": ["-c", "copy"],
    "seg30_hevc.mov": ["-c:v", "libx265", "-preset", "ultrafast", "-crf", "26", "-tag:v", "hvc1"],
    "phone_vertical_upright.mp4": ["-vf", "scale=1080:-2,pad=1080:1920:0:(oh-ih)/2", "-c:v", "libx264", "-preset",
                                   "veryfast", "-crf", "22"],
    "seg_720p30.mp4": ["-vf", "scale=1280:720,fps=30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22"],
    "seg_4k60_60mbps.mp4": ["-t", "15", "-vf", "scale=3840:2160:flags=bicubic", "-c:v", "libx264", "-preset",
                            "ultrafast", "-b:v", "60M"],
    "seg_vfr.mp4": ["-vf", r"select='not(eq(mod(n*7919\,13)\,0)+eq(mod(n*104729\,11)\,0)+eq(mod(n*31\,5)\,0))'",
                    "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22"],
    "screen_recording.mp4": ["-vf", "scale=1280:720,pad=1920:1080:320:200:color=0x2b2b2b,"
                             "drawbox=x=0:y=0:w=1920:h=60:color=0x3c3f41:t=fill,"
                             "drawbox=x=0:y=1000:w=1920:h=80:color=0x1e1e1e:t=fill,"
                             "drawbox=x=40:y=240:w=240:h=640:color=0x444444:t=fill,fps=30",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", "22"],
    "short_6s.mp4": ["-t", "6", "-c", "copy"],
    "short_2s.mp4": ["-t", "2", "-c", "copy"],
    "seg30.mkv": ["-c", "copy"],
    "seg10.webm": ["-t", "10", "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-b:v", "2M"],
}


def ffmpeg() -> str:
    from control_vision.app.media import ffmpeg_executable
    return ffmpeg_executable()


def _ff(*args) -> None:
    subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def make(source: Path, media: Path) -> None:
    media.mkdir(parents=True, exist_ok=True)
    seg = media / "seg30.mp4"
    _ff("-ss", 70, "-t", 30, "-i", source, "-c:v", "libx264", "-preset", "veryfast", "-crf", 20, "-an", seg)
    for name, args in VARIANTS.items():
        _ff("-i", seg, *args, media / name)
    # A phone held upright: the picture stored sideways with a 90 degree display rotation, as phones record it.
    _ff("-i", seg, "-vf", "scale=1080:-2,pad=1080:1920:0:(oh-ih)/2,transpose=1", "-c:v", "libx264", "-preset",
        "veryfast", "-crf", 22, media / "tmp_stored.mp4")
    _ff("-display_rotation", 90, "-i", media / "tmp_stored.mp4", "-c", "copy", media / "phone_vertical_rot90.mp4")
    # A landscape phone upside down: stored flipped, flagged 180.
    _ff("-i", seg, "-vf", "hflip,vflip", "-c:v", "libx264", "-preset", "veryfast", "-crf", 22, media / "tmp_flip.mp4")
    _ff("-display_rotation", 180, "-i", media / "tmp_flip.mp4", "-c", "copy", media / "phone_landscape_rot180.mov")
    _ff("-i", seg, "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-shortest", "-c:v", "copy", "-c:a",
        "aac", media / "with_audio.mp4")
    _ff("-ss", 75.3, "-t", 40, "-i", source, "-map", "0", "-c", "copy", "-avoid_negative_ts", "make_zero",
        media / "livestream_cut_copy.mp4")
    _ff("-ss", 40, "-t", 120, "-i", source, "-vf", "crop=1280:720:320:200,fps=30", "-c:v", "libx264", "-preset",
        "veryfast", "-crf", 23, media / "practice_2min_no_overlay.mp4")
    # Damaged and wrong files.
    data = seg.read_bytes()
    (media / "truncated_half.mp4").write_bytes(data[: len(data) // 2])   # index at the end: nothing plays
    _ff("-i", seg, "-c", "copy", "-movflags", "+faststart", media / "tmp_fast.mp4")
    fast = (media / "tmp_fast.mp4").read_bytes()
    (media / "truncated_faststart_60pct.mp4").write_bytes(fast[: int(len(fast) * 0.6)])   # the first ~18 s play
    broken = bytearray(fast)
    for i in range(len(broken) // 3, 2 * len(broken) // 3, 997):
        broken[i] ^= 0x5A
    (media / "corrupted_middle.mp4").write_bytes(bytes(broken))
    (media / "not_a_video.mp4").write_text("This is not a video, just notes from the match.\n", encoding="utf-8")
    (media / "empty_0_bytes.mp4").write_bytes(b"")
    odd = media / "Matches ünïcode 試合 folder"
    odd.mkdir(exist_ok=True)
    (odd / "Q12 finals — Red é.MP4").write_bytes(data)
    for tmp in media.glob("tmp_*.mp4"):
        tmp.unlink()


def is_link(video: str) -> bool:
    return video.startswith(("http://", "https://"))


def run(video: str, work: Path, speed: str = "balanced", timeout: float = 1500) -> dict:
    """One input through the app window. Returns the record printed by `main`. A link (http/https) is pasted into
    Analyse video's link box and downloaded, then analysed by itself; anything else is chosen as a file."""
    from unittest import mock
    sys.path.insert(0, str(REPO))
    work.mkdir(parents=True, exist_ok=True)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["CONTROL_VISION_CONFIG_DIR"] = str(work / "config")
    os.environ["CONTROL_VISION_SETTINGS"] = str(work / "settings.ini")
    os.environ["CONTROL_VISION_MODELS_DIR"] = str(work / "models")
    (work / "config").mkdir(exist_ok=True)
    (work / "config" / "analysis.json").write_text(json.dumps({"speed": speed, "imgsz": 960}))
    out: dict = {"video": video, "steps": [], "dialogs": [], "messages": []}
    t0 = time.monotonic()

    def step(name, **kw):
        out["steps"].append({"step": name, "t": round(time.monotonic() - t0, 1), **kw})

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
    app = QApplication.instance() or QApplication([])
    from control_vision.app import main_window as mw

    def record(kind):
        def show(parent, title, text, *rest, **kw):
            out["dialogs"].append({"kind": kind, "title": str(title), "text": str(text)})
            return QMessageBox.StandardButton.Ok
        return show

    projects = work / "projects"
    patches = [mock.patch.object(mw.MainWindow, "_default_project_folder", staticmethod(lambda n: projects / n)),
               mock.patch.object(QFileDialog, "getOpenFileName", return_value=(video, ""))]
    patches += [mock.patch.object(QMessageBox, kind, record(kind))
                for kind in ("information", "warning", "critical", "question")]
    for patch in patches:
        patch.start()

    def pump(done, seconds):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            time.sleep(0.02)
        return done()

    window = mw.MainWindow()
    window.resize(1280, 800)
    window.show()
    for name in ("notify", "_show_status"):
        original = getattr(window, name)
        setattr(window, name, lambda text, tone="info", original=original: (out["messages"].append([tone, text]),
                                                                           original(text, tone))[1])
    page = window.analyze_page
    window._go_to_tab(mw.HOME_TAB)
    window.home_page.analyse_btn.click()      # click 1
    if is_link(video):
        page.link_edit.setText(video)         # paste
        page.download_btn.click()             # click 2: download, then the analysis starts by itself
        step("download_clicked", started=window._download_active,
             error=page.error.text() if page.error.isVisible() else "")
        if not pump(lambda: not window._download_active, timeout):
            out["result"] = "hang"
            return out
        video_id = window.video_id
        step("downloaded", video_id=video_id, project=window.project_id,
             error=page.error.text() if page.error.isVisible() else "", details=page.video_details.text())
        if video_id is None:
            out["result"] = "rejected"
            return out
        out["warnings"] = (window.metadata or {}).get("warnings", [])
        step("analysis_started", started=window._analysis_active)
    else:
        page.choose_btn.click()               # click 2
        video_id = window.video_id
        step("chosen", video_id=video_id, project=window.project_id,
             error=page.error.text() if page.error.isVisible() else "", details=page.video_details.text())
        if video_id is None:
            out["result"] = "rejected"
            return out
        out["warnings"] = (window.metadata or {}).get("warnings", [])
        page.analyze_btn.click()              # click 3, while the field finder may still run
        step("analyse_clicked", started=window._analysis_active)
    if window._analysis_active and not pump(lambda: not window._analysis_active, timeout):
        window.cancel_analysis()
        pump(lambda: not window._analysis_active, 120)
        out["result"] = "hang"
        return out
    pump(lambda: window._auto_states.get(video_id) != "running", 180)
    error = page.error.text() if page.error.isVisible() else ""
    result = window.analysis_result
    step("analysis_over", error=error, on_results=window.tabs.currentIndex() == mw.RESULTS_TAB)
    if result is None:
        out["result"], out["error"] = "failed", error
        return out
    out["analysis"] = {"score": result["score"], "score_source": result["score_source"],
                       "shots": len(result["shots"]),
                       "made": sum(s["outcome"] == "made" for s in result["shots"]),
                       "missed": sum(s["outcome"] == "missed" for s in result["shots"]),
                       "tips": len(result["tips"]), "robots": sorted(result["robots"]),
                       "frames": result["frames_analysed"], "window": result["window"],
                       "damaged_after_s": result.get("damaged_after_s"), "elapsed_s": result["elapsed_s"],
                       "device": result["models"]["device_label"]}
    out["field"] = {"state": window._auto_states.get(video_id),
                    "corners": window.db.calibration_for(video_id) is not None}
    project = Path(window.db.path)
    window.db.close()
    window.db = None
    window.close()
    again = mw.MainWindow()
    again.notify = lambda *a, **k: None
    opened = again.open_project_path(project)
    again.load_saved_video_id(video_id)
    saved = again.analysis_result
    out["reopen"] = {"opened": opened, "analysis": saved is not None and len(saved["shots"]) == len(result["shots"]),
                     "corners": again.db.calibration_for(video_id) is not None if again.db else False}
    out["result"] = "worked" if out["reopen"]["analysis"] else "lost-on-reopen"
    return out


def main(argv: list[str]) -> int:
    if argv[:1] == ["make"]:
        make(Path(argv[1]), Path(argv[2]))
        return 0
    if argv[:1] == ["run"]:
        speed = argv[argv.index("--speed") + 1] if "--speed" in argv else "balanced"
        limit = float(argv[argv.index("--timeout") + 1]) if "--timeout" in argv else 1500
        t0 = time.monotonic()
        try:
            out = run(argv[1], Path(argv[2]), speed, limit)
        except Exception:
            out = {"video": argv[1], "result": "crash", "traceback": traceback.format_exc()}
        out["total_s"] = round(time.monotonic() - t0, 1)
        print("E2E_JSON " + json.dumps(out, default=str), flush=True)
        os._exit(0)
    if argv[:1] == ["all"]:
        media, work = Path(argv[1]), Path(argv[2])
        for video in sorted(p for p in media.rglob("*") if p.is_file()):
            slug = video.name.replace(" ", "_")
            try:
                proc = subprocess.run([sys.executable, __file__, "run", str(video), str(work / slug)],
                                      capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      timeout=1800)
                line = next((x[9:] for x in proc.stdout.splitlines() if x.startswith("E2E_JSON ")),
                            json.dumps({"video": str(video), "result": "crash", "stderr": proc.stderr[-2000:]}))
            except subprocess.TimeoutExpired:   # one hung input is a result, not the end of the matrix
                line = json.dumps({"video": str(video), "result": "hang"})
            (work / f"{slug}.json").write_text(line, encoding="utf-8")
            print(slug, json.loads(line).get("result"), flush=True)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
