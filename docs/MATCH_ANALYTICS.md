# Match analytics (per-robot shots, intakes, held balls, tips)

Status: **experimental, started 2026-11-28.** Code in `control_vision/analytics/`; batch and tuning scripts in
`scripts/analytics/`. Shots are checked against 365 hand-labelled shots in 20 matches (`docs/shot_labels/`, from
2026-11-28 afternoon); earlier sections were checked only against official per-alliance results (FIRST, via Control
Scout). There is no intake or per-robot truth, so treat per-robot figures as estimates.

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

Robot identity (R1/R2/B1/B2): an online slot tracker by motion and bumper colour, then, after the video, an identity
repair that re-assigns tracklets to four robots by colour reads, appearance and motion so each robot keeps one name
all match (`analytics/identity.py`; measured in docs/ROBOT_TRACKING.md). Team numbers are typed by the user.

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
with official HIVE tips (Pearson r). Results: `tune_results.json`; final reports in `final/`, with the `final/best_params.json` that made them (swapped in together).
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

## Hand-labelled shots (2026-11-28, afternoon)

Ground truth replaced the correlation objective.

### Labels

- **Where they are:** `docs/shot_labels/`. `LABELING.md` is the guide, `tasks.json` the windows, and there is one JSON
  per match.
- **Matches:** 20 local clips, one per event.
- **Windows:** every 10 s window before an overlay tip step, plus one random 8 s control window per match. 91 windows
  in all (about 1,000 s of video).
- **What they hold:** 365 shots. Each has:
  - launch time and end time;
  - ball type;
  - outcome (`red_cell`, `blue_cell`, `miss` or `unclear`);
  - shooter alliance.

  Each match file also has HIVE CELL boxes, CELL ball-row counts per window, and the tips seen.
- **Who labelled:** Claude subagents, reading contact sheets from the frame generator.
  - Row counts in the CELLs were the cross-check for made shots.
  - Volleys launched from under the HIVE are marked `launch_hidden`.
  - Guesses (which ball of a burst missed, a shooter's alliance) are marked `conf: low`.
- **Weakest clips:**
  - AUBRQ1 Q9: far camera, lower CELLs hidden.
  - USALORQ Q7: the video freezes for about 70 s.
  - USIADAIM2 Q17: mostly low-confidence.
  - USCALASOS2 Q1: its tip windows turned out to be after the match (see below).

### Frame generator

`control_vision/analytics/frames.py`, with the CLI at `scripts/analytics/frame_gen.py`.

- `overview`: one full frame with a pixel grid.
- `pages`: crops at a fixed step (0.25 s, or every 2nd frame for volleys) as 4-column contact sheets with timestamps.
- `trail`: a time-coloured motion image.

At 0.25 s steps on a HIVE crop, individual balls in flight and the CELL ball row are clearly visible. The trail
image is too cluttered (people, camera motion) to label from.

### Scoring

`scripts/analytics/score_labels.py`.

- Engine and label shots are matched one-to-one by launch time within 0.8 s.
- Options:
  - `--label-cells`: judge made shots against the labelled CELL boxes.
  - `--cell-alliance`: take a shot's alliance from the nearest CELL's colour.
  - `--zone-colour`: the automatic version, which colours the learned zones from a median frame.
  - `--grid`: threshold search.
  - `--build`: rebuild the track caches (`track_cache/cv5/<host>/dets/<EV>/<Q>.tracks_<TRACKER_VERSION>.pkl`,
    currently `tracks_v6`; bumping `engine.TRACKER_VERSION` makes every reader rebuild).

### What the labels showed, and the fixes

1. **60 fps streams repeat frames.** Detections sit still for 2-3 frames, then jump. Per-frame speed read
   0, 0, 30, 0, 0, 30, so flights broke into pieces too short to count. 25 of the 55 local clips are 60 fps.
   - Fix: speed is now measured over at least 0.06 s (`SPEED_SPAN_S`).
2. **Robots with unreadable bumpers were dropped from tracking.** Their shots then had no launcher and were thrown
   away. Labellers could read bumpers on almost none of these robots; they used number plates, or ruled an alliance
   out.
   - Fix: colourless robot detections now continue the nearest recent slot by motion.
   - Fix: flights with no identified launcher are kept as unattributed shots (`REQUIRE_OWNER = False`). Many real
     shots come from robots parked under or behind the HIVE, where the launch is hidden.
3. **Balls dumped by a tipping CELL and balls dropping counted as shots.**
   - Fix: a minimum launch elevation, `MIN_LAUNCH_ANGLE_DEG = 30`.
4. **Overlay tip timeline.**
   - Tip-counter rises after the timer reads 0:00 are referee score entry, not shots.
   - Rises before the timer starts are leftovers from the previous match.
   - `OverlayTimeline.live_steps` drops both, and reports use it.
   - USCALASOS2 Q1's counter only updated after the match, so all of its tip windows were post-match.
5. **Alliance from bumper colour is a coin flip.** It was 53% correct on matched shots.
   - Labelled made shots went into their own alliance's CELL 134 times out of 141 (95%).
   - So a shot's alliance now comes from the CELL it ends in or nearest (`report.assign_alliance_by_zone`).
   - The shot is then re-credited to the nearest robot of that alliance at launch.
6. **CELLs hold about 6 balls, then tip.** Labellers repeatedly saw the row reach about 6 just before the tip
   counter rose, sometimes with no visible dump.

### Results (20 matches, 365 labelled shots)

| Setting | Shot recall | Shot precision | Made recall | Hive precision | Alliance acc. |
|---|---|---|---|---|---|
| Before (morning engine, weak-supervision params; first 5 labelled matches) | 0.20 | 0.30 | 0.08 | 0.38 | 0.53 (17 matches) |
| Tuned (speed 2.0, rise 2.0, 3 pts, angle 30, unattributed kept), labelled CELL boxes (`--label-cells --cell-alliance`; each shot uses the boxes labelled nearest its time) | **0.66** | **0.66** | 0.56 | 0.57 | **0.84** |
| Same thresholds, automatic zones (learned end-point zones coloured from pixels; 11-30: side-by-side CELLs no longer merge into one zone) | 0.66 | 0.66 | 0.58 | 0.50 | 0.55 |
| Same thresholds, **detected CELLs** (cells-v1 YOLO, 1 fps; see below) | 0.66 | 0.66 | 0.58 | **0.58** | **0.82** |

- **11-30: speed over a full span; maximum matching.** A young track's first points measured speed over one frame
  (a jittered detection could fake a launch); they now measure forward until a full 0.06 s span exists behind them.
  On detected CELLs: recall 0.637 -> 0.650, made recall 0.555 -> 0.569, alliance 0.824 -> 0.834; on learned zones
  alliance 0.588 -> 0.535 (made recall 0.547 -> 0.569). Scoring now pairs labelled and engine shots with a maximum
  one-to-one matching (fewest unmatched, then closest; closest-first greedy left volley shots unmatched): recall
  0.650 -> 0.656 and alliance 0.834 -> 0.820 on detected CELLs, as the extra pairs are harder ones. Rows above use both.
- **11-30: tracked robots do not jump (tracker v6).** A robot slot still being followed only takes a detection
  within 3 robot sizes of where it should be (plus 6 per second unseen); before, a stray same-colour detection
  anywhere in frame could pull it across the field. A robot whose bumper colour is known never continues the other
  alliance's slot. Shot precision 0.647 -> 0.658 on detected CELLs, the rest unchanged; on learned zones hive precision
  0.489 -> 0.495 and alliance 0.561 -> 0.550; labelled boxes unchanged apart from precision (rebuild with `--build`).
- **11-30: the less-used CELL keeps its zone.** A second learned zone needed 12% of all shot end points, so an
  alliance that shot far less lost its CELL; it now needs 12% of the end points left after the first zone. On
  learned zones: made recall 0.573 -> 0.577, alliance 0.534 -> 0.561, hive precision 0.497 -> 0.489.
- **11-30: labelled CELL boxes per time.** The labelled-box row used every labelled box for every shot; boxes
  are labelled at several times because the camera pans and zooms, so each shot now uses the ones nearest it
  (made recall 0.57 -> 0.54, hive precision 0.53 -> 0.55, alliance 0.85 -> 0.84, before the split-flight and
  full-span changes; the table row has all of them).
- **11-30: one flight split by an occlusion counts once.** A ball lost for a few frames mid-flight comes back as
  a new track; a shot starting within 0.5 s and 40 px of where the previous flight was heading (and away from its
  launch point, so rapid fire stays two shots) continues it. Precision 0.633 -> 0.638 and hive precision
  0.561 -> 0.567 on detected CELLs, recall unchanged.
- **Tuned and scored on the same 20 matches.** Five thresholds were searched, so the numbers are somewhat
  optimistic.
- **Split halves (10 matches each):**

  | Half | Recall | Precision | Alliance |
  |---|---|---|---|
  | A | 0.82 | 0.65 | 0.89 |
  | B | 0.51 | 0.61 | 0.82 |

  The halves differ mainly by camera, not by threshold choice.
- **Hard clips:**
  - USCALACAS1 Q10 (720p, side view) gives 0 engine shots: flights don't climb 2 diameters at 30 degrees.
  - USIALAVM9 Q9 finds 2 of 19.
- **Per-robot attribution is not measured yet.** Labels have alliances, not robot slots.

## HIVE CELL detector (2026-11-29)

Finds the red and blue CELLs every second. These detections replace the learned end-point zones for shot outcome
(did it end in a CELL?) and shot alliance (whose CELL is it nearest?).

### Labels and dataset

- **Labels:** 31 clips (never the 20 shot-labelled matches) at t = 45/90/135/180 s, boxed by Claude labellers
  with the frame generator.
  - The `--zoom` view enlarges the region with a 20 px grid. `--box` draws the boxes for a self-check.
  - Guide and labels: `docs/cell_labels/` (`CELL_LABELING.md`).
  - Mostly hidden CELLs are marked `unsure`. They are greyed out in the image, not labelled.
- **Dataset:** `scripts/analytics/cell_dataset.py`.
  - Labels are copied to frames ±1.5 s and ±3 s away when the image inside every box barely changed (camera still,
    nothing tipped).
  - Train: 254 images (108 labelled + 146 shifted). Val: 16 images from 4 held-out clips.
  - Test: 61 frames from the CELL boxes in the shot labels.
- **Training:** `scripts/analytics/train_cells.py`. YOLO11n at imgsz 960; hue augmentation off, because colour
  is the class.

### Accuracy (conf 0.3, IoU ≥ 0.5)

| Split | CELLs | Recall | Wrong colour | Precision |
|---|---|---|---|---|
| Val (4 held-out clips) | 56 | 0.95 | 0 | 0.98 |
| Test (20 shot-labelled matches) | 173 | 0.96 | 0 | 0.81* |

\* The shot-label CELL lists are not complete, so some "extra" detections are real CELLs.

### Use

- In code: `hive.detect_cells(model, video, every_s=1.0)` returns a track. Pass it as
  `report.build_report(..., cell_track=track)`.
  - **Hive shot:** a shot's tail ends inside a CELL padded by 15%.
  - **Alliance:** the colour of the CELL it hit, or the nearest CELL within 2.5 CELL sizes. The shot is then
    credited to the nearest robot of that alliance.
- Scoring: `score_labels.py --cell-model PATH/best.pt`. Detections are cached under `analytics-v1/cells_det/`.
- Weights: `analytics-v1/cell_runs/cells-v1/weights/best.pt`. They are not committed, because model weights live
  outside the repo.

### Where it runs (2026-11-30)

The CELL detector is installed in the Mac scoring path on all three DormLab minis (amelia, derek, lexie) and runs
in the batch worker on amelia and lexie; derek's worker is stopped, so derek scores only when started. Before this,
only the laptop scoring script used it.

- **Weights:** `~/cv/cells-v1.pt` on each mini, copied by scp like `v040.pt` and `v050.pt` (md5 `e894fe26…`).
- **Code:** `~/cv5/control_vision/analytics/` is synced from the repo. It had been the pre-tuning copy from
  11-28, so the minis also picked up the tuned engine and the overlay `live_steps` fix.
- **Batch worker:** `mac_worker.py` (LaunchAgent `com.cv.worker`) loads `~/cv/cells-v1.pt` when the file exists.
  An optional 5th argument overrides the path.
  - After detection it runs the CELL model once a second on MPS, which takes 8-32 s a match.
  - The track is saved to `cells/<EV>/<Q>.json`, and the report takes shot outcome and alliance from the
    detected CELLs.
  - Without the weights it falls back to learned zones.
  - Reports written before 2026-11-30 used the old engine and zones.
- **One clip:** `mac_score_clip.py CLIP EV Q WEIGHTS IMGSZ` runs the same steps on a local clip and writes to
  `verify/`.
- **Running now:** the workers on amelia and lexie were restarted onto it after their current match. derek's
  worker had already exited and was left stopped.

Check, on one shot-labelled match per mini (laptop clip copied over so label times line up):

| Mini | Match | Run | CELL boxes = laptop | Recall (Mac / laptop) | Hive prec. | Alliance acc. |
|---|---|---|---|---|---|---|
| lexie | USMIKEQ Q18 | full: v0.5 detect + CELLs + overlay on MPS | 720/722, 0 colour flips | 0.81 / 0.79 | 0.60 / 0.60 | 1.00 (30/30) / 1.00 (29/29) |
| amelia | USCALACAS4 Q7 | CELLs + report on MPS, laptop dets | 806/819, 0 colour flips | 0.72 / 0.72 | 0.44 / 0.44 | 0.69 (22/32) / same |
| derek | USIADAIM2 Q17 | CELLs + report on MPS, laptop dets | 840/840, 0 colour flips | 0.73 / 0.73 | 0.56 / 0.56 | 0.95 (19/20) / same |

- amelia and derek reproduce the laptop exactly. Reports were re-made on the minis after the review fixes (the
  nearer-CELL rule for tails inside two padded boxes moved one USIADAIM2 shot to the right alliance, 0.90 -> 0.95).
- On lexie, the MPS ball detections differ slightly from CUDA, which gives one more matched shot. Outcome and
  alliance are unchanged.
- Full v0.5 detection took 18 min on lexie: niced, sharing MPS with the batch worker, on a 60 fps clip.
- amelia and derek reused the laptop's ball detections, because the clip autopilot was mid-run on both.

### CELL-relative shot detection: tried, no gain (2026-12-01)

The idea: use the detected CELL boxes to accept flights that fail the rise or angle test, for side and far
cameras. Two rules were built, unit-tested and swept on the 20 labelled matches (detected CELLs, tuned thresholds):

| Rule | Settings swept | Best result vs. off (recall 0.656, precision 0.658, hive precision 0.579, alliance 0.82) |
|---|---|---|
| Approach: a fast, robot-free flight that starts at least N CELL sizes away and closes in to end in the padded box | pad 0.15/0.4 × start 1.0/1.5/2.5 × approach 0.5/1/2 | 0-2 extra shots, recall unchanged, alliance 0.815-0.82 |
| Drop: a ball first seen above a CELL falling into it, launch time set back by a fixed lead; merged into a rising shot it continues | lead 0.3-1.2 s × fall 0.3-1.0 CELL heights | recall 0.658, precision 0.66, hive precision 0.571, alliance 0.811 |

Both were reverted. Why they cannot help, from the 103 missed made shots:

- 73 have a fast, robot-free ball moving at the target CELL; 19 are slow before arrival, 8 have no moving ball at
  the CELL, 3 are next to a robot.
- Of the 73, **68 are first seen moving already inside the padded CELL box** (5 outside), 34 are seen fast for
  fewer than 3 points, and 22 are first seen in the top 10% of the frame.

On these cameras the upper CELLs sit at the top of the frame, so the rising arc and the apex are cropped or never
detected. The flight exists in the detections only as a ball falling inside the CELL. There is no launch to
measure, so no threshold relative to the CELL recovers it. The per-camera split in recall is about what the frame
contains, not about how flights look from that angle.

### Made shots from CELL fill: measured, not wired in (2026-12-01)

`hive.fill_fraction` was read every 0.25 s on each detected CELL (cells-v1, followed per box so upper and lower
CELLs stay apart) across the label windows of the 20 matches. A made shot is a step up in the median fill
(1 s after minus 1 s before), one event per second at most. Scored by arrival time (within 1 s of a labelled
made shot's `t_end`, same CELL colour) over 274 labelled made shots:

| Signal | Made recall | Made precision | Count error (sum over window × colour) |
|---|---|---|---|
| Flight engine hive shots (detected CELLs) | 0.58 | 0.58 | 181 |
| Fill steps alone, threshold 0.015 / 0.02 / 0.03 | 0.44 / 0.40 / 0.28 | 0.47 / 0.51 / 0.54 | 188 / 170 / 175 |
| Engine + fill steps no engine shot explains, 0.015 / 0.02 / 0.03 | 0.76 / 0.74 / 0.72 | 0.45 / 0.48 / 0.52 | 240 / 216 / 193 |
| max(engine, fill) count per window, 0.03 | - | - | 163 |

- A step separates arrivals from quiet play well (threshold 0.015: 67% of made shots, 2% of quiet 2 s spans),
  and the steps do find made shots the engine misses: combined recall reaches 0.72-0.76.
- But half the fill steps are not made shots. Of the unpaired ones at 0.015: 60 sit within 4 s of a tip of that
  CELL (balls shifting as it tilts and resets), 38 have nothing labelled near them, 26 are near a missed or
  other-CELL shot. Same-colour NECTAR is invisible to `fill_fraction`, and a volley lands as one step.
- Tried and no help: suppressing steps near a sharp fill drop (removes as many real arrivals as false ones,
  because CELLs tip right after volleys), requiring the step to hold for 2 s, and dropping steps while a robot
  box covers the CELL's ball band (precision +0.01; robots rarely cover the raised CELLs).
- Net: F1 0.58 -> 0.60 and count error 181 -> ~163 at best, tuned on the same 20 matches. Too small and too
  likely to be overfit to put into the report. Scripts that produced this were scratch work (fill traces per
  match, then step detection and scoring); rerun from this description if picked up again.

### Next steps

1. Made shots inside the CELL need a better signal than pixel fill: a ball-in-CELL count from the ball detector
   on the CELL crop (each ball found, so colours do not hide each other and a volley counts each ball), or a
   classifier for "ball arriving" on short CELL crops. The tip timeline from the overlay can mask resets.
2. Live mode: wrap `iter_frames` on a camera/stream and call `build_report` every few seconds.

## Known gaps

- Shot labels exist (alliance level, 20 matches), but there are no intake or per-robot labels, so per-robot counts are not measured.
- Flying balls are small and blurred; recall of in-flight detections limits shot counts (main reason for v0.5).
- Shot outcome uses detected CELL boxes when the CELL model is given (otherwise learned zones). A bounce-out that
  ends inside the padded box still counts as a hive shot.
- Live score on the overlay omits end-of-match scoring, so it never equals the official total; only tips are compared.
- Some streams have no CANOPY overlay (or a cropped one); those matches get no tip timeline.
