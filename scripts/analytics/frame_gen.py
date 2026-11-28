"""Frame generator CLI for shot labeling.

  python frame_gen.py overview CLIP OUT.jpg [--t 60]
      one full frame with a 100 px grid in full-resolution coordinates (to pick the HIVE crop)
  python frame_gen.py pages CLIP OUTDIR --crop x0,y0,x1,y1 --win t0,t1 [--win ...] [--step 0.25] [--page 4]
      contact-sheet pages of the crop: one tile every `step` s, `page` seconds per image (4 columns)
  python frame_gen.py trail CLIP OUT.jpg --win t0,t1 [--report final.json]
      time-coloured motion trail of ball-coloured blobs (+ the engine's shots if a report is given)
"""
import argparse, json, sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from control_vision.analytics.frames import contact_sheet, draw_shots, read_window, trail_image  # noqa: E402


def overview(clip, out, t):
    fr, _ = read_window(clip, t, t + 0.05, scale=1.0)
    f = fr[0][1].copy()
    H, W = f.shape[:2]
    for x in range(0, W, 100):
        cv2.line(f, (x, 0), (x, H), (0, 255, 255) if x % 500 == 0 else (200, 200, 200), 1)
        cv2.putText(f, str(x), (x + 2, 14), 0, 0.45, (0, 255, 255), 1)
    for y in range(0, H, 100):
        cv2.line(f, (0, y), (W, y), (0, 255, 255) if y % 500 == 0 else (200, 200, 200), 1)
        cv2.putText(f, str(y), (2, y - 2), 0, 0.45, (0, 255, 255), 1)
    cv2.imwrite(out, cv2.resize(f, (W * 2 // 3, H * 2 // 3)), [cv2.IMWRITE_JPEG_QUALITY, 85])


def pages(clip, outdir, crop, wins, step, page):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for t0, t1 in wins:
        fr, _ = read_window(clip, t0, t1, scale=1.0)
        a = t0
        while a < t1 - 1e-6:
            part = [(t, f) for t, f in fr if a <= t < a + page]
            if part:
                p = outdir / f"{a:07.2f}.jpg"
                cv2.imwrite(str(p), contact_sheet(part, step, 4, 470, crop), [cv2.IMWRITE_JPEG_QUALITY, 85])
                made.append(str(p))
            a += page
    print("\n".join(made))


def trail(clip, out, win, report):
    fr, _ = read_window(clip, win[0], win[1], scale=0.5)
    img = trail_image(fr)
    if report:
        img = draw_shots(img, json.load(open(report))["shots"], 0.5, win[0], win[1])
    cv2.imwrite(out, img)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["overview", "pages", "trail"])
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--t", type=float, default=60.0)
    ap.add_argument("--crop")
    ap.add_argument("--win", action="append", default=[])
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--page", type=float, default=4.0)
    ap.add_argument("--report")
    a = ap.parse_args()
    wins = [tuple(float(v) for v in w.split(",")) for w in a.win]
    if a.cmd == "overview":
        overview(a.clip, a.out, a.t)
    elif a.cmd == "pages":
        pages(a.clip, a.out, tuple(int(v) for v in a.crop.split(",")), wins, a.step, a.page)
    else:
        trail(a.clip, a.out, wins[0], a.report)
