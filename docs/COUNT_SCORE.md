# Count and score: what works and what does not (Dec 6, 2026)

Plan: [COUNT_SCORE_PLAN.md](COUNT_SCORE_PLAN.md). Code: `control_vision/analytics/count.py` (counts),
`control_vision/analytics/score.py` (points, running score, comparison), tests in `tests/test_count_score.py`.
Every number below comes from real match video run through the detector, checked against the official FTCScout
breakdown of the same match. Nothing was hand-entered.

## How to run it

One video, end to end (the same analysis the app runs, then count and score):

```powershell
python scripts/analytics/score_video.py MATCH.mp4 v050.pt cells-v1.pt out.json --official USWASAM1.json --match 3
```

Many matches from the batch caches (detections, CELL boxes and overlay readings the Mac minis keep):

```powershell
python scripts/analytics/tip_eval.py FTCSCOUT_DIR OUT ROOT1 ROOT2 ...
python scripts/analytics/count_eval.py ROOT FTCSCOUT_DIR OUT --roots ROOT2,ROOT3
```

`FTCSCOUT_DIR` holds `https://api.ftcscout.org/rest/v1/events/2026/<code>/matches` for each competition.

## What it counts

| Count | How | Result |
|---|---|---|
| HIVE TIPs | each tip turns the HIVE over, so the upward CELL's box changes shape and stays changed (5 s); a change both HIVEs make together is the camera | works on most cameras, see below |
| AUTO vs TELEOP tips | the match clock from the overlay timer | 80% exact for AUTO tips |
| Balls in the upward CELL | ball boxes inside the upward CELL box (or ball-coloured pixels in it) | does not work yet: the detector misses most balls sitting in a CELL |
| Balls to tip | the CELL's level before this match's tips, minus the level now | shown; limited by the CELL count |
| LEAVE | robots that left their start position during AUTO | does not work yet: robots at the wall are often not detected at the start. Where the stream shows the overlay, its per-robot LEAVE marks are read instead (98% of marks right, `PARK.md`) |
| PARK | each robot's footprint against its loading zone, found on the zone's tape (`PARK.md`) | experimental, not in the score: about half of alliance results right on 20 clips |
| Shots, intakes, balls held, tips per robot | existing engine and report (`MATCH_ANALYTICS.md`) | passed through unchanged |
| FLOWER, GARDEN, fouls | not seen | not counted; shown as the official remainder |

## Points

Checked against real breakdowns (USMIMIQ1 Q1 red: HIVE 56 = 2 TELEOP tips x 20 + 8 CELL balls x 2; the parts add
up to the official total including the 20-point foul credit). LEAVE 3, PARK 5, TIP 20, CELL ball 2, FLOWER 2 per
ball + 5 bottom NECTAR bonus, GARDEN 1, MINOR / MAJOR foul 5 / 20 to the opponent. The brief's list was right;
FLOWER, GARDEN and fouls were the missing rows.

Vision points = LEAVE + TIPs + CELL balls. They are compared with the official points for the same parts, and the
official total and the overlay's last live score are shown beside them.

## Results

### HIVE TIPs, 2,603 matches from 126 competitions (US and Australia)

Competitions are split by a fixed hash of the event code. Settings were chosen on the "dev" third only.

| Split | Alliance-matches | Exact | Within 1 | MAE | Guess-the-average MAE | Mean tips (vision / official) |
|---|---:|---:|---:|---:|---:|---|
| dev (41 competitions) | 1,830 | 59.2% | 84.5% | 0.71 | 1.22 | 1.57 / 1.75 |
| **test (85 competitions)** | **3,376** | **58.5%** | **83.5%** | **0.72** | 1.14 | 1.28 / 1.56 |

Against the overlay's tip times (within 4 s): recall 0.55, precision 0.64 on test. Reading the overlay's tip
counter is still far more accurate: 97.5% exact on the same test matches (3,185 with an overlay).

What changed to get here (all on dev):
- First version, a change in the number of CELL boxes: MAE 1.9, precision 0.34. On far cameras the lower CELL's
  box flickers in and out of detection, which looked like a tip.
- Upward CELL shape only (centre height and height, in CELL widths): MAE 1.04.
- Finer scale (0.15 CELL widths) and a 5 s hold: MAE 0.71.

### Balls left in the upward CELL, 2,831 US matches (detector boxes)

| Split | Alliance-matches | Exact | Within 1 | MAE | Guess-the-average MAE | Mean (vision / official) |
|---|---:|---:|---:|---:|---:|---|
| dev | 1,920 | 39.4% | 52.2% | 1.81 | 1.77 | 0.80 / 2.53 |
| test | 3,698 | 37.2% | 47.9% | 1.97 | 1.76 | 0.70 / 2.61 |

This is no better than guessing the average. The v0.5 detector was trained on labels that rarely box balls inside a
CELL (behind clear plastic, often at the top edge of the frame), so it sees about a quarter of them. Changing the
end-of-match window (1 s before to 6 s after, up to 20 s before) moved test MAE only between 1.89 and 2.09.
Ball-coloured pixels in saved CELL crops (Australian matches, area per ball fitted on the non-holdout
competitions) were not better either: MAE 2.19 on the fitting matches. A ball-in-CELL counter needs its own labels
(next steps).

### Ball trajectories (shots), 2,845 cached matches from 135 competitions + 171 Australian matches

Each tracked flight has a path, a release point, the launching robot, launch speed and angle, and made or missed
(it ends in a CELL zone). There is no per-shot truth, so `scripts/analytics/shot_eval.py` checks the shots against
what the official breakdown has per alliance: HIVE points (TIPs x 20 + CELL balls x 2). Every one of those balls
went in by a shot. The line from made shots to HIVE points was fitted on the dev competitions only.

| Set | Alliance-matches | Shots / made per alliance | Correlation, made shots vs HIVE points | HIVE points MAE from made shots | Guess-the-average MAE | Made shots per official tip (median) |
|---|---:|---|---:|---:|---:|---:|
| Cached matches, dev (41 competitions) | 1,944 | 18.8 / 11.5 | 0.72 | 15.2 | 23.8 | 6.4 |
| **Cached matches, test (94 competitions)** | **3,746** | 18.3 / 11.0 | **0.72** | **15.2** | 23.3 | 6.5 |
| Australian late season + AUCMP, 77 matches (6 competitions, fit on their own dev half) | 154 | 22.3 / 14.6 | 0.67 | 19.7 | 30.5 | 6.5 |
| Australian, 144 matches: test half (3 competitions, fit on the other 3) | 162 | 31.3 / 20.3 | 0.66 | 23.3 | 36.7 | 7.5 |
| **Australian, all 171 matches: test half (3 competitions, fit on the other 3)** | **216** | 36.1 / 24.4 | **0.73** | **21.4** | 40.6 | 8.0 |

- Made shots carry most of the HIVE signal: correlation 0.72 against 0.69 for all shots, and the error drops a
  third compared with guessing the average.
- 84% of test shots have a launching robot (release point credited to a robot); 60% are made.
- In 7% of alliance-matches with at least one official tip (208 of 2,876 on test) no made shot was seen: flights
  hidden behind robots or the HIVE, or a camera too far away for the ball tracker.
- About 6.5 made shots per official tip fits a CELL that tips after about six balls, so the tracker is not wildly
  over- or under-counting made shots on average. This is an average check, not a per-shot check.

Per shot, against the hand labels (`docs/shot_labels/`: 366 shots in 91 windows of 20 matches; launch times
matched one-to-one within 0.8 s by `score_labels.py`). Re-run Dec 6 on the current engine (tracker v7, after the
Dec 2 robot-identity repair and the Dec 3 flight-end change), tracks rebuilt from the minis' cv5 detections, tuned
thresholds, made or missed judged against the labelled CELL boxes:

| Engine | Shot recall | Shot precision | Made recall | Made precision | Alliance correct |
|---|---:|---:|---:|---:|---:|
| Nov 30 (tracker v6, `MATCH_ANALYTICS.md`) | 0.66 | 0.66 | 0.56 | 0.57 | 0.84 |
| **Dec 6 (tracker v7)** | **0.653** | **0.642** | **0.544** | **0.546** | **0.854** |

- Two thirds of real shots are found, at launch time within 0.8 s, and two thirds of found shots are real. The
  release point is the launch position at that time.
- Made or missed is right for about half: most missed made shots are seen only as a ball falling inside the CELL,
  because the rising arc is cut off at the top of the frame (`MATCH_ANALYTICS.md`).
- Without CELL boxes (outcome from learned end-point zones, no colour), made recall is 0.569 but made precision drops
  to 0.48 and the alliance is right for only 27% of shots, so the CELL detector is what makes shot alliances usable.

The app's `counts` now has a `shots` block per alliance (shots, made, missed per period, release points, median
launch speed and angle).

### Whole score, Australian matches (all quals processed so far)

Five late-season competitions (AUMPQ1/2, AUBRQ2/3, AUWAQ) and the Australia Championship (AUCMP). Vision points
(LEAVE + TIPs + CELL balls) against the official points for the same parts. Re-run at 16:30 Dec 6 on all 171
matches. The earlier runs had 35, then 78, then 144. The last 27 were AUCMP matches whose stream YouTube was still
processing; once it finished, the minis cut and analyzed them with the same command:

| Set | Matches | Tip count exact (AUTO / TELEOP) | Vision points within 10 of official | Vision points MAE | Winner agrees with official |
|---|---:|---|---:|---:|---:|
| Late-season qualifiers | 108 (was 107, 62) | 81% / 73% (was 80% / 73%) | 53% | 17.1 (was 17.2) | 72% |
| AUCMP (championship) | 63 (was 37, 16) | 58% / 41% (was 51% / 35%) | 23% (was 19%) | 37.6 (was 48.3) | 67% (was 51%) |
| All | 171 (was 144) | 72% / 61% | 42% | 24.6 | 70% |

The larger sample pulls the late-season numbers down (the first 62 matches were the easier cameras) and the
championship numbers up; these are the better estimates. These counts use v0.5 detections, which never saw AUCMP, so
AUCMP stays a fair test of counting even though its frames now go into detector training. At the championship
alliances made many more TELEOP tips (3.43 per alliance on average against 1.35), and vision sees 2.60 of them: it
misses tips that follow each other quickly. Per-match rows are in the evaluation output (`matches.jsonl`).

### US matches, whole score

On the test competitions (1,865 matches) vision points are within 10 of the official points for the same parts for
45% of alliances (MAE 20.7, mostly the CELL undercount), and the higher vision score is the official winner in
62% of matches. The parts vision cannot see (PARK, FLOWER, GARDEN, fouls) average 16.6 points per alliance.

### One full match through the app path: Salk Q3

`score_video.py` on the Salk Q3 video (a camera that crops the top of the HIVE, the hardest case), 15 frames a
second, 697 s on the laptop GPU while training ran:

| | Red vision / official | Blue vision / official |
|---|---|---|
| AUTO tips | 2 / 2 | 0 / 0 |
| TELEOP tips | 2 / 5 | 5 / 4 |
| CELL balls at end | 1 / 6 | 0 / 0 |
| LEAVE | 0 / 2 | 1 / 1 |
| Vision points / official same parts | 82 / 158 | 103 / 83 |
| Official total / overlay last live score | 180 / 156 | 103 / 93 |

Vision gets the winner wrong here.

## What works, what does not

Works:
- The full chain runs on real full matches: video -> detections -> CELL boxes -> counts -> points -> running score
  -> comparison with the official breakdown, in the app's analysis (`run.analyze_video` now returns `counts`,
  `vision_score` and `running_score`) and in batch.
- HIVE TIPs from vision alone on most qualifier cameras (85% exact on late-season Australian qualifiers, 58.5% on
  85 US/AU test competitions), with AUTO/TELEOP split by the match clock.
- The point table, checked against official breakdowns.

Does not work yet:
- Balls left in the CELL (the detector misses them), LEAVE (robots at the wall missed at the start), PARK (needs
  a calibrated field), FLOWER and GARDEN (not looked at).
- Fast tip sequences at the championship.

## Detector v0.7 (YOLO11m, 960 px)

Trained on the laptop RTX 4050 on the human-checked biobuzz-v4 event split (train 5,576 / val 873 images), 23:14
Dec 5 to 06:17 Dec 6 (7.0 h wall clock, including a one-hour pause). Early stopping ended it after 39 of 40 epochs; the best
epoch was 24, val mAP50 0.910, mAP50-95 0.683.

On the human-checked holdout competitions (USAZFLQ, USWASAM1: 660 images, 9,918 boxes, never used for training or
choosing a model), `scripts/analytics/holdout_eval.py`, Ultralytics validator at confidence 0.001:

| Model | mAP50 | mAP50-95 | robot | pollen | red nectar | blue nectar |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n (class project model, same split) | 0.852 | 0.652 | 0.929 | 0.840 | 0.884 | 0.756 |
| **v0.7 YOLO11m** | **0.857** | **0.652** | 0.940 | 0.846 | 0.878 | 0.765 |
| v0.5 YOLO11s (current app model) | 0.870 | 0.663 | 0.945 | 0.846 | 0.896 | 0.791 |
| v0.8.1 (v0.7 + 2,666 machine-labelled Australian frames) | 0.858 | 0.654 | 0.942 | 0.843 | 0.876 | 0.769 |
| v0.8.2 (stock yolo11m + the same frames, best epoch 15 of 33 run) | 0.847 | 0.641 | 0.952 | 0.829 | 0.876 | 0.729 |
| **v0.9.0 YOLO11s (v0.5 + 2,666 v0.5-labelled Australian frames, Mac mini)** | **0.874** | **0.671** | 0.953 | 0.842 | 0.900 | 0.802 |

The larger model alone did not help: v0.7 is level with YOLO11n trained on the same images and a little below v0.5.
The amount and kind of training data matter more than model size here. v0.5 stays the app model.

Round 1 (`train_chain.py`, started on its own at 06:27): v0.7 labelled 2,666 frames from 81 Australian matches
(AUCMP included; 59 matches skipped, 50 with the HIVE cut off), then fine-tuned from v0.7 on the human split plus
those frames (lr0 0.002). Early stopping ended it after 16 epochs (2.7 h): validation mAP50 was 0.908 after epoch 1
and drifted to about 0.89 while training loss kept falling, so the run kept its epoch-1 weights. On the holdout it is
level with v0.7 (0.858 against 0.857). Machine labels from a teacher that is no better than v0.5 did not add anything.
Round 2 (v0.8.2) is not a v0.8.1 fine-tune. Its first launch at 09:21 loaded v0.8.1 (649/649 weights
transferred), but the process died before its first checkpoint. The watcher's resume passed only `--resume`, so
train_v7.py started over from stock yolo11m.pt with its defaults (40 epochs, lr0 0.01; log: "Transferred 643/649
items"). v0.8.2 is therefore a COCO-start model trained on the human split plus the round 2 machine labels, which
were made by v0.8.1. Its validation mAP50 peaked at 0.901 at epoch 15. The resume now passes the round's own
model, epochs, hours and lr0. The chain config can also fix the teacher and student; both now point at v0.5. From
its next start, the watcher skips a round when the frames, teacher and student are all unchanged. A model replaces
v0.5 only if it beats v0.5's 0.870 holdout mAP50.

On the holdout, v0.8.2's best weights (epoch 15, saved before the run stopped) score 0.847 mAP50: below v0.5
(0.870), v0.7 (0.857) and v0.8.1 (0.858). v0.5 stays the app model. Round 2 never reached epoch 40. It died four
times with "forrtl: error (200): program aborting due to window-CLOSE event": the Intel Fortran runtime that
numpy and torch load with MKL ends the process when a console it is attached to closes. The launcher now sets
`FOR_DISABLE_CONSOLE_CTRL_HANDLER=1` to turn that off. The laptop then shut down unexpectedly twice under training
load (17:30 and 17:39, Kernel-Power 41), with the last checkpoint at epoch 33. GPU training on the laptop is paused
until that is understood.

Round 3 (v0.9.0) ran on lexie's Apple M4 GPU (MPS) with `scripts/analytics/mini_train_loop.sh`. v0.5 labelled
2,666 Australian frames (60 matches skipped, the same filter as before) and was also the starting weights, trained on
the human split plus those frames at lr0 0.002. It ran from 18:55 to 03:32 at about 22 minutes per epoch. Early
stopping ended it after epoch 23. Its best validation mAP50 was 0.906 at epoch 17. On the holdout, scored on the
laptop CPU in the same run as v0.5 (which scored 0.8695 again), v0.9.0 scores 0.8742 mAP50 and 0.6705 mAP50-95.
That passes the 0.870 bar. The gain is small, 0.005 mAP50. Robot, red nectar and blue nectar went up (blue nectar
the most, 0.791 to 0.802) and pollen went down a little (0.846 to 0.842). Precision fell from 0.833 to 0.827 and
recall rose from 0.807 to 0.822. The shot and tip numbers above were all measured with v0.5 detections and have not
been rerun with v0.9.0. The published app model is still v0.5 until v0.9.0 is attached to a release and
`control_vision/config/model_download.json` points at it.

## Next steps

1. Ball-in-CELL counter: label balls on CELL crops (the Mac worker now saves them for every match, about once a
   second) and train a small detector on the crops; check against `dcHivePollenNectar`.
2. LEAVE from tracked robot positions on a calibrated field (field keypoint model) rather than raw boxes. PARK is
   judged that way now (`PARK.md`) but is right for only about half of alliance results; the overlay's per-robot P
   row is read for AUTO PARK where a stream shows it (95% of marks right).
3. Until then, the overlay's tip counter (97% exact) is the better tip source where a stream shows it.
