"""Fetch every finished 2026 BIOBUZZ event with clips from Control Scout's public API and write a match manifest.

Each row: event, match label, YouTube videoId, clip start/end seconds, teams and the official alliance scores
(total/auto/teleop/endgame/pen/tips). Official scores are the ground truth for alliance-level checks.
"""
import json, time, urllib.request, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = (HERE.parent if (HERE.parent / "data").exists() else HERE.parents[2] / "analytics-v1") / "data"
ev = json.load(open(ROOT / "events.json"))["events"]
todo = [e for e in ev if e.get("video") == "clips" and e["status"] in ("finished", "live")]
rows, dropped = [], []
(ROOT / "events").mkdir(parents=True, exist_ok=True)
for i, e in enumerate(todo):
    out = ROOT / "events" / f"{e['code']}.json"
    if out.exists() and e["status"] == "live":
        try:
            out.unlink()  # a live event's snapshot is missing its later matches and final scores
        except OSError as exc:
            print("cannot refresh live event", e["code"], exc, file=sys.stderr)
            dropped.append(e["code"])
            continue
    if out.exists():
        try:
            json.load(open(out))
        except (ValueError, OSError):
            print("unreadable cache, re-fetching", e["code"], file=sys.stderr)
            try:
                out.unlink()
            except OSError:
                pass
    if not out.exists():
        for attempt in range(3):
            try:
                req = urllib.request.Request(f"https://controlscout.org/api/events/2026/{e['code']}",
                                             headers={"User-Agent": "control-vision-research"})
                body = urllib.request.urlopen(req, timeout=60).read()
                tmp = out.with_name(out.name + ".tmp")
                tmp.write_bytes(body)
                tmp.replace(out)
                break
            except Exception as exc:
                print("retry", e["code"], exc, file=sys.stderr); time.sleep(5)
        time.sleep(0.7)
    try:
        d = json.load(open(out))
    except Exception as exc:
        print("skip event", e["code"], type(exc).__name__, exc, file=sys.stderr)
        dropped.append(e["code"])
        continue
    try:
        ev_rows = []
        for m in d.get("matches", []):
            c = m.get("clip")
            if not c or not m.get("played"):
                continue
            ev_rows.append({"event": e["code"], "label": m["label"], "level": m["level"], "videoId": c["videoId"],
                            "t": c["t"], "end": c.get("end"),
                            "red": [t["number"] for t in m["red"]["teams"]],
                            "blue": [t["number"] for t in m["blue"]["teams"]],
                            "red_score": m["red"].get("score"), "blue_score": m["blue"].get("score")})
    except (KeyError, TypeError, AttributeError) as exc:  # a malformed match: this event is dropped, not the run
        print("skip event", e["code"], "malformed match", type(exc).__name__, exc, file=sys.stderr)
        dropped.append(e["code"])
        continue
    rows += ev_rows
    print(i, e["code"], len(rows), flush=True)
if dropped:  # a partial manifest would silently drop those events from every worker
    sys.exit(f"{len(dropped)} events could not be read ({', '.join(dropped[:10])}); manifest.json left unchanged")
prev = ROOT / "manifest.json"
if not rows and prev.exists() and prev.stat().st_size > 2:
    sys.exit("fetch produced no matches; the existing manifest.json was kept")
tmp = ROOT / "manifest.json.tmp"
json.dump(rows, open(tmp, "w"), indent=0)
tmp.replace(ROOT / "manifest.json")
print("matches", len(rows))
