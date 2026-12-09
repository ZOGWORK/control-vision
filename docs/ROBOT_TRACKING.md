# Robot tracking: one name per robot, all match

Per-robot results (shots, made, intakes, held balls, tips, photos) hang off four robot names: **Red 1, Red 2,
Blue 1, Blue 2** (R1, R2, B1, B2 in the result file; **Robot 1, Robot 2** for a one-alliance practice video). Those
names are only useful if each one follows the same physical robot for the whole video. This page describes how the
analysis keeps them stable, how that was measured, and what is still wrong.

## The problem

The online tracker (`analytics/engine.py`, `RobotTracker`) names robots frame by frame. It matches each robot box to
the slot whose robot was nearest, inside the alliance its bumper colour reads. It cannot look ahead, and it often
cannot read a bumper colour (a robot turned away, a dark bumper, a body colour that hides it). A box with no colour
read continues the nearest slot of *either* alliance. So, on real matches:

- two robots of one alliance that cross trade names (Red 1 becomes Red 2 and back);
- a robot whose bumpers are unreadable is carried by whichever slot is nearest, including the other alliance's
  (on USALATQ Q12, the Athens Qualifier clip, the green red-alliance robot 27305 rides in Blue 2 for long stretches,
  which is the red robot seen in one of Blue 2's photos);
- the HIVE, a person or a duplicate box can be picked up as a robot;
- a robot that no slot takes is not tracked at all (27305 was untracked for most of Q12's pre-match).

## The fix: identity repair after the video (`analytics/identity.py`)

The online tracker still runs as before (it is what a live feed would use). It now logs every robot box it saw, with
the slot it gave it (or none) and its bumper colour, and every third frame an appearance signature of the box. When
the video ends, `MatchAnalyzer.finish` re-decides who is who with the whole match known:

1. **Pieces.** Each slot's boxes are cut into short pieces wherever a swap could have happened: a gap of 0.4 s,
   a jump of more than 1.2 robot sizes, the box touching another robot's box (start and end of the contact), or the
   box suddenly looking unlike the piece so far. Boxes no slot took are chained into pieces by overlap. Inside a
   piece the robot is almost surely the same one.
2. **Evidence per piece.** Bumper colour reads (red/blue votes) and an appearance signature: hue/saturation and
   grey-level histograms of the top and bottom half of the box (56 numbers; robots differ in colour and build far
   more than in outline). Same robot vs. other robots on the labelled clips: Hellinger distance about 0.13-0.26 to
   its own mean, 0.25-0.47 to the others.
3. **Global assignment.** A beam search (48 hypotheses) gives the pieces, in time order, to at most four identities:
   - hard rule: two pieces seen at the same time are two robots;
   - costs per detection: colour reads unlike the identity's own reads; appearance distance to the identity's
     robot; a jump the robot could not make in the gap (one robot size plus 2.5 per second unseen);
   - leaving a piece out also costs, so only boxes that fit no robot (HIVE, people, a duplicate box over a robot)
     go without a name;
   - a second search compares every piece with each identity's *whole-match* model, which revisits early
     decisions made when an identity had seen little.
4. **Alliance names.** Each identity's alliance is the majority of its own colour reads, at most two per alliance
   (with three "red" identities, the least convinced becomes blue: a match has two of each). Colour is compared with
   the robot's own reads rather than a fixed alliance, so a venue where a blue robot's body reads red still keeps that
   robot apart from the others. Red 1 / Red 2 are in order of first appearance (left first when together).

Then every downstream number uses the repaired names:

- **shots and intakes** are renamed by (online slot, time) -> identity; one that belonged to a box left out goes to
  the nearest robot at that moment (`MatchAnalyzer._rename_events`), and a shot's alliance follows its robot;
- **robot paths** (used to re-credit shots by CELL colour, and for `seen_s`) are rebuilt per identity;
- **photos** (`analytics/snapshots.py`): candidates are kept for every robot box, per slot and per 10 s, with the
  detection they came from and its bumper colour. At export each candidate goes to the robot it turned out to be;
  a crop whose bumpers read the other alliance is not that robot and is dropped, an unreadable one counts a third,
  and a crop whose box overlaps another robot's counts a third (two robots in the picture).

The repair takes about 5 s for a full match on a laptop CPU (numpy only, no model). `TRACKER_VERSION` is now `v7`.
`MatchAnalyzer.repair_identities = False` turns it off (used for the "before" numbers).

## How it was measured

Ground truth was built by looking at sampled frames, independent of any tracker:

- `scripts/analytics/identity_dump.py` runs the app's detector (v0.6.0, imgsz 960; 60 fps clips at stride 2) once
  over a clip and saves detections and robot crops.
- `scripts/analytics/identity_eval.py pages` draws every robot box (score >= 0.35) of one frame every 2 s side by
  side; a person names each box as one of the match's four robots (number plates, body, build), `?` when unsure or
  two robots share the box, `x` when it is not a robot. Alliances come from the official schedule (team numbers on
  the plates). USALATQ Q12 was labelled by hand; the other five by agents following the same guide, with plates
  cross-checked against the schedule (one agent's alliances were wrong and were corrected) and spot-checked.
- Labels live in `tests/fixtures/robot_identity/<CLIP>.txt` (readable) and `<CLIP>.json` (frozen
  `[frame, detection, robot]` rows; tied to that detector's output for the clip).
- `identity_eval.py score` runs the tracker over the saved detections and compares.

Metrics (labelled robot boxes only):

- **ID accuracy**: name the four robots one-to-one with the tracker's names in the best possible way; the share of
  labelled boxes given exactly their robot's name. Boxes given no name count as wrong. 1.0 = every robot kept one
  name all match. This is the headline number.
- **Purity**: per name, the share of its boxes that are its most frequent robot.
- **Switches**: per name, how often the robot under it changes in time order (2 s samples), summed. Crude: it counts
  more when coverage goes up.
- **Coverage**: labelled boxes given any name. **Alliance errors**: boxes named for the wrong alliance.

Six clips from six venues (Alabama, Netherlands, California, Australia, Iowa, Michigan), 2218 labelled boxes.
Weights were tuned on the first five; **USMIBEQ Q23 was held out** and only scored at the end.

| Clip | Boxes | ID accuracy | Purity | Switches | Coverage | Alliance errors | Not-robot boxes named |
|---|---|---|---|---|---|---|---|
| USALATQ_Q12 (Athens) | 227 | 0.56 -> **0.91** | 0.70 -> 0.92 | 29 -> 20 | 0.80 -> 0.99 | 13 -> 14 | 2/4 -> 4/4 |
| NLRON_Q17 | 432 | 0.29 -> **0.99** | 0.48 -> 0.99 | 22 -> 6 | 0.59 -> 0.99 | 127 -> 189 | - |
| USCALASOS1_Q13 | 411 | 0.38 -> **0.62** | 0.51 -> 0.73 | 42 -> 50 | 0.84 -> 0.92 | 86 -> 96 | - |
| AUBRQ1_Q9 | 322 | 0.53 -> **0.89** | 0.74 -> 0.96 | 30 -> 18 | 0.78 -> 0.93 | 39 -> 7 | 10/11 -> 11/11 |
| USIACONEM6_Q10 | 407 | 0.38 -> **0.89** | 0.60 -> 0.90 | 25 -> 26 | 0.63 -> 0.99 | 5 -> 5 | - |
| USMIBEQ_Q23 (held out) | 419 | 0.49 -> **0.71** | 0.66 -> 0.81 | 24 -> 24 | 0.75 -> 0.88 | 71 -> 98 | - |
| **Mean** | | 0.44 -> **0.84** | 0.62 -> 0.89 | 172 -> 144 | 0.73 -> 0.95 | | |

Before = tracker v6 (online slots only). After = v7 (online slots + identity repair).

Parameter sweeps (appearance weight, drop cost, colour weight, motion weight, refinement passes) moved the mean of
the five tuning clips by at most about 0.01 around the chosen values, except a high appearance weight with a low
drop cost, which collapses (0.42). The method is not finely tuned to these clips.

## Robot cards on USALATQ Q12 (Athens), full app pipeline

All four photos per robot (best first), from `analyze_video` on the clip with the repair off and on
(`docs/design/robot-identity/`):

- Before (`q12-photos-before.jpg`): Red 1 and Red 2 are both 24378; Blue 1 shows 24378 and the green red-alliance
  27305; Blue 2 shows 27305 twice (the reported "red robot in Blue 2's photos").
- After (`q12-photos-after.jpg`): Red 1 = 24378, Red 2 = 27305 (all four photos), Blue 1 = 35722, Blue 2 = 30403.
  Still imperfect: Red 1's best photo has 27305 partly behind 24378 (one detector box over both), and Blue 1's last
  alternate is a box over 35722 and 30403.

Photos must now look like their robot's whole-match appearance (a crop at distance 0.45 or more from it is dropped,
closer ones count more) and not be far bigger than the robot's usual box.

| Before | After |
|---|---|
| ![before](design/robot-identity/q12-cards-before.png) | ![after](design/robot-identity/q12-cards-after.png) |

## Robots that are not there: off the field, split, or never moving

Users saw four robots listed for every video, a two-robot practice run included, and robots "outside the field".
Three causes, three fixes (measured with detector v0.9.0, the app's 30 fps reading, on the laptop's RTX 4050):

1. **Off the field.** Nothing used the field: any robot box anywhere in the picture (a robot queueing, a robot on a
   cart) could take a slot. Now every frame first loses its robot boxes whose ground point (bottom middle) maps more
   than 1.5 ft outside the 12 ft field (`RobotTracker.without_off_field`), so the tracker, the live picture, the
   LEAVE count and robot photos all see the same robots. The field is the video's saved corners (Field map, which
   the user may have fixed) or, without them, the field model on 5 frames of the analysed part, used only at
   confidence >= 0.5. Below that (a hand-held camera, a home field the model does not know: it put the practice
   field's far edge mid-carpet) every box counts, as before. Robot boxes dropped (any detector score): USALORQ Q7
   2,303, WA Salk Q12 1,498, NLRON Q13 2, Dragatrons 25.
2. **One robot split over four names.** The identity repair gave a piece to an empty identity for almost nothing
   (only the unknown-appearance cost), while joining the robot's own identity cost its colour misreads and
   appearance change. So a solo robot, lost and found again, filled all four names. Starting an identity now costs
   `NEW_IDENTITY_COST` = 25. Swept 0 / 10 / 25 / 50 / 100 / 200 on v0.9.0 dumps of 4 labelled matches (USALATQ Q12,
   AUBRQ1 Q9, USCALASOS1 Q13, NLRON Q17) and 4 practice videos: at 25 no detection of the 4 matches changes name
   (from 100 up, NLRON Q17 does); robots on the solo videos go from 4 to 1-2.
3. **Not robots at all** (`identity.not_robots`, after the repair). An identity seen under 2 s (a quarter of a
   shorter video) is a box that came and went. One that never moves (ground point spread under 0.3 of its width,
   over 20 s or more) and stands more than a robot width outside the area the moving robots drove over is not a
   robot: a patterned wall hanging (practice video) and a tray of balls (solo 213), both boxed in most frames.
   A robot dead on the field stays inside that area and stays a robot; a solo robot with no moving robot to compare
   with is never dropped this way. Dropped identities lose their detections like boxes the repair leaves out: their
   shots go to the nearest robot or to none (the 8 and 23 shots of those two went to none), their slot stays empty.
   Each robot's spread is in the report as `moved`; the dropped names as `not_robots`.

Robots listed, before -> after (all three, as the app runs):

| Video | Robots | Before | After |
|---|---|---|---|
| BIOBUZZ practice (2 robots) | 2 | 4 | 2 |
| Calamari solo | 1 | 4 | 1 |
| Solo 213 | 1 | 3 | 1 |
| Dragatrons solo | 1 | 4 | 2 |
| 5 qualification matches (NLRON Q13, USALORQ Q7, USARBEQ Q7/Q19, WA Salk Q12) | 4 | 4 | 4 |

Shots found are unchanged on all nine except WA Salk Q12 (104 before, 105 after).

Not fixed: Dragatrons keeps a second robot (30 s, drives, detector sure of it: not checked by eye yet). The
labelled identity fixtures could not be re-scored: they are tied to detector v0.6.0's boxes, and those weights are no
longer on the laptop, the minis or GitHub.

## What is still wrong

- **USCALASOS1 Q13 (0.62) and USMIBEQ Q23 (0.71).** In both, two robots look alike to a colour histogram (grey
  frames; appearance distance between them 0.27-0.32, about the same as within one robot across views) and their
  bumper reads are unreliable, so the repair cannot always tell which of the two a piece is. Q13's red 26836 is
  split between Blue 1 and Red 2, sharing them with blue 19900; Q23's red 18975 is split over three names.
- **Alliance colour itself.** Alliance comes from the bumper-colour reader, and on some venues it is wrong for a
  whole robot: NLRON's blue 16402 has a red-painted body (read red 98% of the time), so its identity is called Red;
  USMIBEQ's red 18975 reads blue (blue panels). The repair keeps those robots apart (NLRON ID accuracy 0.99) but
  cannot fix their colour, which is why alliance errors rise on those two clips. Colour reads on labelled boxes,
  right when a colour was read: Q12 99%, CONEM6 98%, MIBEQ 87%, SOS1 75%, NLRON 48%. Reading only the lower part of
  the box (where bumpers are) was tried and was not better on these clips. The Red/Blue toggle on each robot card
  fixes a robot's alliance by hand.
- **Non-robot boxes.** The few HIVE/people boxes labelled `x` (15 in six clips) are now usually named as a robot
  (they fit somewhere for free when that robot is off screen). They are short; they rarely hold a shot.
- **Duplicate boxes.** When the detector puts two boxes on one robot, only one can carry its name; the other goes to
  another identity or none. These count against ID accuracy above.
- **Camera cuts in pre-match footage.** Broadcast close-ups change a robot's look and position; the motion cost
  then treats the cut as a jump. Within the match (one wide shot) this is rare.

## Re-running

```
python scripts/analytics/identity_dump.py CLIP.mp4 OUT/USALATQ_Q12 --detector .../best.pt
python scripts/analytics/identity_eval.py score OUT/USALATQ_Q12 ... --tracker v6
python scripts/analytics/identity_eval.py score OUT/USALATQ_Q12 ...            # repaired
```

The dump folder's name must be the clip name of a fixture. To label a new clip: `identity_eval.py pages OUT/CLIP`,
write `tests/fixtures/robot_identity/CLIP.txt` (format in USALATQ_Q12.txt), then `identity_eval.py fixture OUT/CLIP`.

Unit tests (no GPU, no video): `tests/test_robot_identity.py`.
