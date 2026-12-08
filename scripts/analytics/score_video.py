"""Count and score one match video end to end, and compare with the official result when it is given.

python score_video.py VIDEO DETECTOR CELL_MODEL OUT.json [--official FTCSCOUT_EVENT.json --match N]
                      [--fps 15] [--start S] [--end S]

Runs the same analysis as the app (`analytics.run.analyze_video`: detector, CELL detector, score overlay for the
match clock), then the counts and score (`analytics.count`, `analytics.score`). Prints the counts, the vision score
and, with --official (FTCScout /rest/v1/events/2026/<code>/matches JSON) and --match, the official breakdown beside
it. Writes the full result to OUT.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from control_vision.analytics.run import AnalysisOptions, analyze_video  # noqa: E402
from control_vision.analytics.score import SEEN, compare  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("detector")
    ap.add_argument("cell_model")
    ap.add_argument("out")
    ap.add_argument("--official")
    ap.add_argument("--match", type=int)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    opts = AnalysisOptions(detector=a.detector, cell_model=a.cell_model, target_fps=a.fps, start_s=a.start,
                           end_s=a.end, device=a.device)
    last = [0.0]

    def progress(stage, frac, detail):
        if time.monotonic() - last[0] > 10:
            last[0] = time.monotonic()
            print(f"{stage} {frac:.0%} {detail}", flush=True)

    result = analyze_video(a.video, opts, progress=progress)
    counts = result["counts"]
    if a.official and a.match:
        ms = [m for m in json.loads(Path(a.official).read_text(encoding="utf-8"))
              if m.get("tournamentLevel") == "Quals" and m.get("id") == a.match]
        if ms and ms[0].get("scores"):
            result["compare"] = compare(counts, ms[0]["scores"],   # the overlay's own reading, without the CELL balls added
                                        {al: result["alliances"][al].get("score_overlay") for al in ("red", "blue")}
                                        if result.get("overlay_present") else None)
    Path(a.out).write_text(json.dumps(result, indent=1, default=float))

    print(f"\n{Path(a.video).name}: analysed {result['frames_analysed']} frames in {result['elapsed_s']} s; "
          f"tips from {counts['tip_source'] if counts else '-'}; clock {counts and counts['clock']}")
    for al in ("red", "blue"):
        c = counts["alliances"][al]
        print(f"  {al:4s} CELL balls at end {c['cell_end']}, tips {c['auto_tips']} auto + {c['teleop_tips']} teleop "
              f"at {[x['t'] for x in c['tips']]}, leave {c.get('leave')}, balls to tip {c['balls_to_tip']}, "
              f"vision points (leave+tips+CELL) {result['vision_score'][al]['seen_total']}")
    if "compare" in result:
        cmp = result["compare"]
        for al in ("red", "blue"):
            parts = ", ".join(f"{k} {cmp[al]['counts'][k]['vision']}/{cmp[al]['counts'][k]['official']}" for k in SEEN)
            print(f"  {al:4s} vision/official: {parts}; points {cmp[al]['vision_seen']}/{cmp[al]['official_seen']} "
                  f"(official total {cmp[al]['official_total']}, overlay last live score {cmp[al]['overlay_final']})")
        print(f"  winner: vision {cmp['winner']['vision']}, official {cmp['winner']['official']}")


if __name__ == "__main__":
    main()
