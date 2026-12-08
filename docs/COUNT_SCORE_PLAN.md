# Count and score plan (Dec 5-7, 2026)

Goal: go past detection. From one match video, count what happened per alliance and turn the counts into a
BIOBUZZ score with a running total, then check every count against the official result. In parallel, add more
real match video and train a larger detector.

Due for the class demo: Monday Dec 7. Prediction (who is likely to win) and real-time use are later; see the end.

## What already exists (do not redo)

- Detector v0.5 (YOLO11s, 960 px): robot, pollen, red nectar, blue nectar. CELL detector cells-v1 (YOLO11n):
  red and blue CELL boxes, about 1 per second.
- `analytics/engine.py`: robot slots R1, R2, B1, B2, ball tracks, shots with trajectories, intakes, balls held.
- `analytics/overlay.py`: reads the FTC Live overlay (score, timer, tip counter).
- `analytics/report.py`: shot outcome by CELL, tips per robot, shots per tip.
- Mac minis: v0.5 detections, CELL tracks and overlay readings for about 2,400 real matches from 134 events,
  plus the official alliance scores for 3,156 matches.

## Ground truth

FTCScout's public match API (`/rest/v1/events/2026/<code>/matches`) has the official breakdown for each alliance:
`autoLeave1/2`, `autoParkPoints1/2`, `autoHiveTips`, `dcHiveTips`, `dcHivePollenNectar` (balls left in the
upward CELL), `dcParkPoints1/2`, `dcFlowerPoints`, `dcGardenPollenNectar`, fouls and `totalPoints`. Every count
below is compared with its official field, per alliance, per match.

## Point values (checked against the manual and the official breakdowns)

| Achievement | Points | Official field |
|---|---:|---|
| LEAVE (robot off the wall at end of AUTO) | 3 each | `autoLeave1/2` |
| PARK in the loading zone (end of AUTO, end of match) | 5 each | `autoParkPoints*`, `dcParkPoints*` |
| HIVE TIP | 20 each | `autoHiveTips`, `dcHiveTips` |
| Ball left in the upward CELL at the end | 2 each | `dcHivePollenNectar` |
| Ball in an owned FLOWER | 2 each, plus 5 bottom NECTAR bonus | `dcFlowerPoints` |
| Ball in a GARDEN | 1 each | `dcGardenPollenNectar` |
| Fouls | 5 minor, 20 major, to the opponent | `penaltyPointsByOpp` |

Checked on a real match (USMIMIQ1 Q1 red): `dcHivePoints` 56 = 2 teleop tips x 20 + 8 balls x 2. The brief's
list (leave 3, tip 20, park 5, 2 per ball in the up CELL) is right; FLOWER, GARDEN and fouls are the missing rows.

## Count (from detector boxes over time)

| Count | How | Checked against |
|---|---|---|
| Balls in each CELL over time | ball boxes inside the upward CELL box (the higher of the two boxes of a colour), median over a short window | `dcHivePollenNectar` at the end |
| HIVE TIPs | the upward CELL's ball count drops sharply and stays down (a tip dumps it) | official tips; overlay tip times |
| Balls to tip | measured: the CELL count just before each tip, per camera; "to tip" = that level minus now | shown, not scored |
| Tips per robot | existing: the alliance robot with most CELL shots before the tip | no per-robot truth |
| Balls inside each robot | existing intake/shot ledger (`held`) | no truth; shown as an estimate |
| LEAVE | each robot slot moves more than one robot length during AUTO | `autoLeave` count |
| PARK | robot inside its loading zone at the end; needs field geometry | `dcParkPoints`; only where the field is calibrated |
| Shots and trajectories | existing engine | 365 hand-labelled shots |

Tracking: the existing slot tracker plus identity repair is kept (ByteTrack/BoT-SORT were tried in the app; the
slot tracker is what the analytics measurements use). Field zones come from the CELL boxes in image space; PARK
needs a field homography and is reported only when one exists.

## Score

Per alliance: LEAVE x3 + TIPs x20 + upward-CELL balls x2 + PARK x5. FLOWER, GARDEN and fouls are not seen and are
listed as "not counted". A running score is kept over the match ("if the match ended now"). Each match gets:
vision score, official score, official score without the parts vision cannot see, and the overlay's last live
score where the overlay exists.

## Data

- New competitions, late season only: Australia Championship (AUCMP, Dec 5), Sydney North Macquarie Park
  (AUMPQ1/2, Nov 28-29), South Bank (AUBRQ3), Brisbane North (AUBRQ2), South Australia (AUWAQ). Early-season
  events (Nov 7) are skipped.
- AUCMP is a holdout competition: never used for training; used to test counting and scoring.
- Matches where the HIVE is cropped are skipped for training frames: both alliances' CELLs must be fully inside
  the frame (CELL detector).
- Whole competitions stay in one split. The existing human-checked holdouts (High Country USAZFLQ, Salk USWASAM1)
  stay untouched.
- The Mac minis download each clip, run v0.5 + CELLs + overlay, keep sampled frames for training, then delete it.

## Training

YOLO11m at 960 px on the RTX 4050: the human-checked biobuzz-v4 train split plus frames from the new
competitions labelled by v0.5 (marked as machine labels, not hand-checked). Judged only on the human-checked
holdout, against YOLO11n (the SDET model) and v0.5, and by counting accuracy on AUCMP.

## Labels on screen

Short names: "robot", "pollen", "red nectar", "blue nectar" (not "yellow pollen").

## Later (notes only)

- Prediction: per-team vision stats (tips, CELL balls, shots, leave/park) feed Control Scout as features.
- Real time: the engine is already online; it needs a stream source and a periodic report.
