# Match analytics (per-robot shots, intakes, held balls, tips)

Status: **experimental, started 2026-11-28.** Code in `control_vision/analytics/`; batch and tuning scripts in
`scripts/analytics/`. No hand-labelled shot or intake truth exists yet, so every number below is checked only
against official per-alliance results (FIRST, via Control Scout). Treat per-robot figures as estimates.

## What it produces

For each robot slot (R1, R2, B1, B2) and each alliance, from one match video:

| Output | How |
|---|---|
| Pollen / nectar collected | intake = a resting ball that vanishes under a robot box and does not reappear |
| Shots (pollen / nectar) | a ball that leaves a robot and flies freely: fast (>= threshold ft/s), rising, outside every robot box |
| Shot trajectory | the tracked ball path (t, x, y) for every shot |
| Launch speed and angle | first ~5 flight frames; ball's own diameter (2.8 / 3.6 in) is the local scale (apparent speed) |
| Hive shots / accuracy | flight end inside a target zone learned per clip (densest cluster of flight end points = HIVE cells) |
| Balls held over time | inferred preload + intakes - shots, clamped to 0..4 |
| HIVE tips per robot | tip-counter steps read from the FTC Live "CANOPY" overlay, credited to the alliance robot with most hive shots before the tip |
| Shots per tip | the alliance's shots (and hive shots) since its previous tip |

Robot identity is a slot (R1/R2/B1/B2) kept by motion continuity within each alliance colour; mapping slots to
team numbers still needs a seed (start positions) and can swap when robots cross.

## Pipeline

1. `detect.py` — YOLO detector (robot, yellow_pollen, red_nectar, blue_nectar) per frame; robot alliance colour
   from bumper pixels is stored with each robot box. Output `.npz` (about 1-2 MB per match).
2. `engine.py` — online robot slot tracker, ball tracker (greedy assignment with motion prediction), shot and intake
   extraction. Everything only uses past frames, so the same code runs on a live feed.
3. `overlay.py` — finds the CANOPY score band (top or bottom, either alliance on the left), reads score, timer and the
   per-alliance tip counter (its position moves in endgame, so it is located as a white one-digit box).
4. `report.py` — target zones, shot outcomes, tip attribution, held timeline, per-robot and per-alliance JSON.

## Real time

The engine is online (frame in, state out). Measured detection speed: YOLO11n at 640 on an Apple M4 (MPS) ran a
full 4-minute 30 fps match (7,200 frames) in about 50 s, i.e. ~140 fps, so live 30 fps analysis is within reach on a
Mac mini or the RTX 4050. The live version needs a frame source (camera / stream URL; `iter_frames` already accepts
a camera index) and a periodic `report.build_report` call; the overlay reader runs at 1 sample per second.

## Detector v0.5.0 candidate

YOLO11s at imgsz 960 (balls are only a few pixels at 640 on 1080p streams), trained on biobuzz-v4 from the paused
YOLO11s run. Script `work/detector-v4/scripts/train_v5.py`. Evaluation vs v0.4.0 on val and the three holdout
sets is appended to `work/detector-v4/eval/V050_EVAL.jsonl` by `scripts/analytics/post_train.sh`.

### Result (2026-11-28, conf 0.25, mAP50; holdouts never used for training or tuning)

| Set | v0.4.0 (11n @640) | v0.5.0 (11s @960) | Notes |
|---|---|---|---|
| val (all) | 0.762 | **0.832** | pollen 0.778 -> 0.845, red nectar 0.706 -> 0.873, blue nectar 0.715 -> 0.774, robot 0.850 -> 0.836 |
| High Country holdout | **0.891** | 0.883 | robot 0.901 -> 0.881 (worse), pollen 0.785 -> 0.803 |
| Salk Q3 holdout | 0.918 | 0.916 | about equal |
| High Country shot windows | 0.628 | **0.708** | pollen 0.693 -> 0.776, blue nectar 0.507 -> 0.729, recall 0.680 -> 0.707 |

v0.5 is the analytics model (balls in shot windows are what shots depend on). It is slightly worse on robots at
High Country, so the desktop app's robot tracking keeps v0.4.0 until that is fixed. Training took 10 epochs, about
1 h on the RTX 4050 (`runs-v0.5.0/biobuzz-0.5.0-s960`); raw numbers in `work/detector-v4/eval/V050_EVAL.jsonl`.

## Validation and tuning

`scripts/analytics/tune.py` syncs detections from the Mac minis, caches ball tracks per match, grid-searches the
shot thresholds (speed, rise, zone radius) and keeps the setting whose per-alliance hive-shot counts correlate best
with official HIVE tips (Pearson r). Results: `tune_results.json`, `best_params.json`; final reports in `final/`.
This is weak supervision: it rewards counts that move with tips, not exact counts.

First round (v0.4.0 detections, 158 matches / 316 alliance-matches from 100+ events): best r = 0.30 between
alliance hive shots and official tips (speed >= 6 ft/s, no rise requirement, 3-point flights). Alliances with tips
averaged 3.2 hive shots per tip, but alliances with no tip still averaged 2.9 hive shots, so the shot/outcome
signal is weak with v0.4 detections; looser thresholds kept raising r, which points at missed flights (recall),
not false shots, as the main error. Rounds on v0.5 detections follow in `tune_results.json`.

### Results so far (2026-11-28 morning)

| Check | Result |
|---|---|
| Overlay found (sampled frames, 54 clips) | 47 / 54 |
| Overlay final tip count == official tips | 364 / 396 alliance-matches (92%) |
| Tip timeline (per-level first steady time) sums to official tips | 384 / 396 (97%) |
| Hive shots vs official tips, Pearson r (v0.4 dets, 158 matches) | 0.30 |
| Hive shots vs official tips, Pearson r (v0.5 dets, 55 / 85 / 95 matches) | 0.44 / 0.41 / 0.37 |
| Tips with an own-alliance hive shot in the 10 s before (v0.5, 269 tips) | 42% (random-time baseline 35%) |

Reading: tip counts and tip times from the overlay are reliable. Shot events are not yet: the v0.5 detector does
see shot volleys (checked by eye on NLRON Q17, 108-117 s: a red robot firing bursts into the red cell, found by the
engine after the two-hypothesis tracker change), but across matches shots cluster before tips only slightly more
than at random, and shots by the *other* alliance show a similar lift. Likely causes, in order: robot alliance
colour from bumper pixels is noisy (shots credited to the wrong alliance), the hive "zone" learned from end points
is coarse, and volleys still split into fragments. Per-robot tips and shots-per-tip therefore inherit this noise.

### Next steps

1. Label shots on ~20 matches (tip timestamps make this fast: the shots that caused each tip are in the seconds before
   it), then measure shot recall/precision directly instead of by correlation.
2. Robot alliance and identity: use the overlay's team list and starting positions, plus a small colour classifier
   trained on bumper crops, instead of HSV thresholds.
3. HIVE cell detector (add a class or locate the red/blue cells once per clip) so "made" means the ball entered the
   cell, and count balls resting in each cell over time.
4. Live mode: wrap `iter_frames` on a camera/stream and call `build_report` every few seconds.

## Known gaps

- No ground-truth shot/intake labels; accuracy of per-robot counts is not measured.
- Flying balls are small and blurred; recall of in-flight detections limits shot counts (main reason for v0.5).
- Shot outcome uses learned end-point zones, not a HIVE detector; bounce-outs near the cell count as hive shots.
- Live score on the overlay omits end-of-match scoring, so it never equals the official total; only tips are compared.
- Some streams have no CANOPY overlay (or a cropped one); those matches get no tip timeline.
