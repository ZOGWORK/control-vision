# PARK from robot positions (Dec 9, 2026): experimental

PARK is 5 points per robot that is at least partly inside its alliance's LOADING ZONE at the end of AUTO, and again
at the end of the match (Competition Manual TU12, 9.3, 10.5.4). Official results record it per robot
(`autoParkPoints1/2`, `dcParkPoints1/2`), so it is one of the few per-robot facts vision can be checked against.

The analysis now judges PARK for each robot (`control_vision/analytics/park.py`, result keys `park` and
`robots[name].park`). **It is experimental and is not added to any score**: on the matches measured below it is right
for about half of the alliance results it judges.

## How it works

1. **Where the zones are.** Seen from the audience, red's zone is on the left wall in the fifth tile row from the
   audience, blue's on the right wall in the second row; each is one tile (about 23 in) long and 11 in deep, bounded
   by tape (Figures 9-2, 9-3, 9-5). The layout turns into itself by half a turn.
2. **Found on their tape, not only from the field fit.** The field model's fit is typically 9-11 in off on venues it
   never saw (`FIELD_CALIBRATION.md`), as much as the zone is deep. On a frame shortly before the match, when the
   rules keep robots out of the zones (G304), the tape of each zone's colour is looked for within 2 ft of where the
   fit puts it. The inside of the bracket must be floor (a red banner or bumper is not tape), each of the three tape
   edges must show, and an edge may sit up to 4.5 in from the others along the wall (the fit stretches as well as
   shifts). Streams film from the audience, so the field is taken as seen from there unless the tape is only found
   half a turn round (a camera behind the field: USIAWINBM1 and USIAWINBM2 below).
3. **The same view at the end of AUTO and at the buzzer.** Streams zoom, pan and cut between cameras. The frame at
   each moment is matched to the one before the match (ORB features inside the field, a RANSAC homography): the same
   view, or the same view panned or zoomed, keeps the zones found on the tape. After a cut to another camera the field
   model fits that view and the tape is looked for again; if it is not found, that moment is not judged for that
   alliance.
4. **Robots.** Each robot's repaired path gives its box; the box's bottom edge projected onto the floor, carried one
   robot width away from the camera, is its footprint. It is parked when the footprint overlaps its zone grown by
   0.25 ft, for the majority of its samples in the 4 s after AUTO (robots may not move in the transition) or around the
   buzzer (from 0.5 s before to 3 s after).

A saved field (Field map corners) is used for the whole video; the tape is still looked for.

## Measured

20 hand-labelled match clips (`docs/shot_labels`), detector v0.9.0, field model v1, laptop RTX 4050, compared with
the official per-robot PARK from FTCScout. A result is one alliance at one moment (0, 1 or 2 robots parked).

| | Alliance results judged | Exact | Within 1 |
|---|---:|---:|---:|
| AUTO PARK | 14 of 34 | 6 (43%) | 13 |
| TELEOP PARK | 13 of 34 | 5 (38%) | 10 |

The other 6 alliance results (3 clips) have no match clock (their streams show no FTC score overlay) and are not
counted in the 34. Margins of 0 and 0.5 ft give 50% / 31% and 43% / 38%.

Earlier versions, on the same clips, for comparison:

| Version | AUTO exact | TELEOP exact |
|---|---:|---:|
| One field fit for the whole video, the turn from where the robots start (first 3 clips only) | 2 of 2 | 1 of 2 |
| The field fitted again at each moment, the turn from where the robots start | 15 of 30 (50%) | 7 of 28 (25%) |
| Zones found on their tape, any of the 4 turns | 2 of 10 (20%) | 1 of 10 (10%) |
| Zones found on their tape, audience view or half a turn (this version) | 6 of 14 (43%) | 5 of 13 (38%) |

What was learned:

- **The robots' starting places do not tell the turn.** The tracker gave two robots the same name at the start on
  USIAMILKM5 and named a robot by the centre line with the other alliance; that vote picked a quarter turn on clips
  filmed from the audience. The tape decides it; the two Bettendorf clips really are filmed from behind the field.
- **Looking for the tape anywhere finds other things**: the overlay's red "Red" banner and the blue CELL frame matched
  better than the real tape on USMIKEQ. Hence the floor-inside test, the small search and no quarter turns.
- **The tape is often hidden**: drive teams and coaches stand by their loading zone, so red's tape is not found on 8
  of the 15 clips where the field was found before the match.
- **Most remaining misses count too few parked robots**: the robot is not in the tracker's paths at the buzzer
  (USMIKEQ: 3 red robot-moments not seen) or stands just outside the zone in the picture. At the buzzer people walk
  onto the field and stand in front of robots.

## What would make it work

1. **The overlay's P row.** The FTC Live overlay shows a tick or cross for each robot's AUTO PARK (the P row next to
   the LEAVE row), entered by the scorekeeper. It matched the official AUTO PARK on USALATQ Q12, USALORQ Q7 and
   USIAMILKM5 Q15, and not on USCALASOS2 Q1 (a scrimmage).
   Reading it as the overlay's tip counter is read (97-100% exact) is the better AUTO PARK source where a stream
   shows it; TELEOP PARK is not on the live overlay.
2. **Robots at the buzzer.** Keep each robot's last position when it is hidden for a few seconds at the end (people
   walking on), and check that robots against the wall are not dropped by the off-field filter when the fit is off.
3. **More clips.** These are 20 clips; any number here moves by several points with one clip.

## Reproducing

The scripts are outside the repo (`C:\cvpark`): `park_eval.py run CLIPS OUT` analyses each clip and saves the robot
paths and clock; `tape_eval.py [margins]` finds the views on the clips and compares with FTCScout.
