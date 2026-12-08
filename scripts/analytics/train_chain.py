"""Keep detector training going with no one watching: resume a run that died, and when a run ends, relabel the
new competitions' frames with the newest model and start the next fine-tune.

python train_chain.py CONFIG.json

CONFIG.json (paths on this machine):
{
  "python": ".../python.exe",                  # the CUDA venv
  "scripts": ".../control-vision/scripts/analytics",
  "work": "C:/Users/mksus/cv-train",           # runs, logs, datasets
  "human_data": ".../biobuzz-v4-split.data.yaml",   # human-checked event split (train + val)
  "cell_model": ".../cells-v1.pt",
  "current": {"name": "biobuzz-0.7.0-m960", "data": "...data.yaml", "out": "runs", "epochs": 40},
  "minis": [["amelia", "100.102.119.75"], ...], "ssh_key": ".../dormlab_windows_ed25519",
  "frame_dirs": ["cv7", "cvframes"],           # folders on each mini holding frames/EV/Q/*.jpg (+ cells/)
  "exclude": "USAZFLQ,USWASAM1",               # human-checked holdout competitions: never trained on
  "round_hours": 7,
  "teacher": ".../v050.pt",                    # optional: label with this model instead of the last round's best
  "student": ".../v050.pt",                    # optional: start each round from this model instead of the last best
  "tag": "s960"                                # optional: run name suffix (biobuzz-0.8.N-TAG), default m960
}

Every action is appended to WORK/train_chain.log. State (round number, current run) is in WORK/train_chain.json, so
the watcher itself can be stopped and started again at any time. A run that dies is resumed from its last.pt (at
most 5 times in a row, then it waits 30 minutes). Footage, frames and weights stay on this machine and the minis.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CFG = json.loads(Path(sys.argv[1]).read_text())
WORK = Path(CFG["work"])
LOG = WORK / "train_chain.log"
STATE = WORK / "train_chain.json"
sys.path.insert(0, CFG["scripts"])
from train_v7 import run_dir  # noqa: E402


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"round": 0, "current": CFG["current"], "restarts": 0}


def save_state(st: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)


def training_alive() -> bool:
    """A train_v7.py process exists (running or suspended)."""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                          "Where-Object { $_.CommandLine -match 'train_v7.py' } | Measure-Object | "
                          "Select-Object -ExpandProperty Count"], capture_output=True, text=True)
    try:
        return int(out.stdout.strip() or 0) > 0
    except ValueError:
        return True   # cannot tell: do not start a second run


def run_finished(cur: dict) -> bool:
    """Ultralytics marks a finished run by writing the final weights and the record's `finished` stamp."""
    rec = Path(CFG["work"]) / cur["out"] / f"{cur['name']}.record.json"
    if rec.exists() and "finished" in json.loads(rec.read_text()):
        return True
    rd = run_dir(Path(CFG["work"]) / cur["out"], cur["name"])
    res = rd / "results.csv"
    if res.exists() and cur.get("epochs"):
        rows = [l for l in res.read_text().splitlines()[1:] if l.strip()]
        return len(rows) >= cur["epochs"]
    return False


def launch(args: list, logname: str) -> None:
    logf = open(WORK / logname, "a", encoding="utf-8")
    flags = 0x00000008 | 0x00000200   # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    # Round 2 died four times with "forrtl: error (200): program aborting due to window-CLOSE event": the Intel
    # Fortran runtime (loaded with numpy/torch MKL) kills the process on a console close event. This turns its
    # handler off.
    env = dict(os.environ, FOR_DISABLE_CONSOLE_CTRL_HANDLER="1")
    subprocess.Popen([CFG["python"], "-u", str(Path(CFG["scripts"]) / "train_v7.py"), *args], cwd=str(WORK),
                     stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags, env=env)


def train_args(cur: dict) -> list:
    args = [cur["data"], cur["out"], "--name", cur["name"]]
    for key in ("model", "epochs", "hours", "lr0"):
        if cur.get(key) is not None:
            args += [f"--{key}", str(cur[key])]
    return args


def resume(cur: dict) -> None:
    # Pass the round's own settings too: a run that died before its first checkpoint starts over with them, not with
    # train_v7's defaults (round 2 restarted from stock yolo11m.pt at lr 0.01 because only --resume was passed).
    launch(train_args(cur) + ["--resume"], f"{cur['name']}.log")


def sync_frames(dest: Path) -> None:
    """Copy frames/ and cells/ from every mini folder (tar over ssh; only small JPEGs and JSON)."""
    for user, host in CFG["minis"]:
        for d in CFG["frame_dirs"]:
            cmd = (f'ssh -i "{CFG["ssh_key"]}" -o BatchMode=yes -o ConnectTimeout=20 {user}@{host} '
                   f'"cd ~/{d} 2>/dev/null && tar cf - frames cells 2>/dev/null" | tar xf - -C "{dest.as_posix()}"')
            r = subprocess.run([CFG.get("bash", "bash"), "-c", cmd], capture_output=True, text=True)
            if r.returncode:
                log(f"sync {user}:{d} returned {r.returncode} {r.stderr[-200:]}")


def next_round(st: dict) -> None:
    cur = st["current"]
    best = run_dir(Path(CFG["work"]) / cur["out"], cur["name"]) / "weights" / "best.pt"
    n = st["round"] + 1
    data_dir = WORK / "au-data"
    data_dir.mkdir(exist_ok=True)
    log(f"round {n}: syncing frames from the minis")
    sync_frames(data_dir)
    # Round 1 on 2,666 frames ended at its epoch-1 weights (holdout mAP50 0.858, level with its teacher), so a
    # round on the same frames is wasted GPU time: wait for new frames instead.
    teacher = Path(CFG.get("teacher") or best)
    student = Path(CFG.get("student") or best)
    frames = sum(1 for p in (data_dir / "frames").rglob("*") if p.is_file())
    key = f"{frames} {teacher} {student}"
    if key == st.get("labelled_key"):
        log(f"round {n}: no new frames and no new teacher since the last round ({frames}); checking again in 1 h")
        time.sleep(3600)
        return
    st["labelled_key"] = key
    pseudo = WORK / f"pseudo-r{n}"
    log(f"round {n}: labelling {frames} frames with {teacher}")
    r = subprocess.run([CFG["python"], str(Path(CFG["scripts"]) / "pseudo_dataset.py"), str(data_dir / "frames"),
                        str(data_dir), str(teacher), str(pseudo), "--exclude", CFG["exclude"], "--tta",
                        "--cell-model", CFG["cell_model"]], capture_output=True, text=True)
    log(f"round {n}: labels: {r.stdout.strip()[-300:]} {r.stderr.strip()[-300:] if r.returncode else ''}")
    human = Path(CFG["human_data"])
    hy = human.read_text()
    root = next(l.split(":", 1)[1].strip() for l in hy.splitlines() if l.startswith("path:"))
    yaml = WORK / f"round{n}.data.yaml"
    yaml.write_text(f"path: {root}\ntrain:\n  - images/train\n  - {(pseudo / 'images').as_posix()}\n"
                    "val: images/val\nnames:\n  0: robot\n  1: yellow_pollen\n  2: red_nectar\n  3: blue_nectar\n")
    name = f"biobuzz-0.8.{n}-{CFG.get('tag', 'm960')}"
    cur = {"name": name, "data": str(yaml), "out": "runs", "epochs": 100, "model": str(student),
           "hours": CFG["round_hours"], "lr0": 0.002, "teacher": str(teacher)}
    st.update(round=n, restarts=0, current=cur)
    save_state(st)
    log(f"round {n}: training {name} from {student} for {CFG['round_hours']} h on human split + machine labels")
    launch(train_args(cur), f"{name}.log")


def main() -> None:
    st = load_state()
    save_state(st)
    log(f"watcher started; round {st['round']}, current run {st['current']['name']}")
    while True:
        try:
            if training_alive():
                time.sleep(120)
                continue
            time.sleep(30)
            if training_alive():   # a run just starting
                continue
            cur = st["current"]
            if run_finished(cur):
                log(f"{cur['name']} finished")
                next_round(st)
                time.sleep(300)
                continue
            if st["restarts"] >= 5:
                log(f"{cur['name']} died 5 times in a row; waiting 30 min before trying again")
                st["restarts"] = 0
                save_state(st)
                time.sleep(1800)
                continue
            st["restarts"] += 1
            save_state(st)
            log(f"{cur['name']} is not running and not finished: resuming from last.pt (restart {st['restarts']})")
            resume(cur)
            time.sleep(300)
        except Exception as exc:   # the watcher itself must not die
            log(f"watcher error: {exc!r}")
            time.sleep(300)


if __name__ == "__main__":
    main()
