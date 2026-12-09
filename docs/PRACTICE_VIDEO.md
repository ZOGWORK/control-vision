# Practice video in, analysis out (Dec 8, 2026)

The path a team takes with its own video: paste a link on Analyse video, the app downloads it and analyses it
without a score overlay. This page records three real public solo runs through that path, against a hand count of
each, and what changed.

## How it was run

- **Driver:** `scripts/e2e_video_pass.py run URL WORK_DIR` builds the real `MainWindow` offscreen, pastes the link
  into Analyse video, presses **Download and analyse**, waits for the download and the analysis that starts by
  itself, then closes the project and opens it again (as in `E2E_VIDEO_PASS.md`).
- **Models:** detector v0.5 (the published one), CELL model cells-v1, field model field-v1. Speed "Balanced"
  (30 frames a second), imgsz 960, CPU only (torch CPU build from `requirements.txt`).
- **Videos** (public YouTube uploads, one robot each, no score overlay; media stays outside the repository):

| Video | Length | Claimed score |
|---|---|---|
| Team Calamari #10084, "200 point solo practice match" (`_FnEyh9Na4g`) | 2:52, 1080p60 | 200 |
| 16010 Astra Machina, "BioBuzz Solo World Record (213 Points)" (`0fcxhiDK4ik`) | 2:41, 1080p30 | 213 |
| 10653 Dragatrons, "BioBuzz Solo World Record (222 Points)" (`kwYU2RU7V14`) | 2:50, 1080p30 | 222 |

- **Hand count:** every shot, made or missed, and every HIVE TIP, read off 0.25 s contact sheets as in
  `shot_labels/LABELING.md`. 16010 is filmed through a black net, so its made/missed split is mostly low confidence
  (17 of 20 volleys); its tips are clear.

## Results

All three worked end to end: link pasted, downloaded (10-16 s), analysed, saved, reopened with the same analysis.
Analysis took 15 minutes for the 30 fps videos and 44 minutes for the 60 fps one on this laptop's CPU.

| Video | Hand: shots / made / missed / tips | App before: shots / made / tips, score | App now: tips, score |
|---|---|---|---|
| Calamari (blue) | 82 / 71 / 11 / 9 | 79 / 55 / **0**, 56 | **9**, 194 |
| 16010 (red) | 89 / 86 / 0 / 9 | 64 / 33 / **0**, 64 | **9**, 182 |
| Dragatrons (red) | 84 / 82 / 2 / 10 | 78 / 66 / **0**, 132 | **10**, 208 |

"Before" is `main` at 610a87c through the window; "now" is this branch's scoring applied to the same analysis
(v0.5 detections; scored on lexie with `score_video.py`, the same `analyze_video`).

- **Tips were 0 on every practice video**: they came only from the score overlay. Now, with no overlay, tips come
  from the HIVE turning over (`count.detect_tips_stable`, the CELL boxes' pose): 9, 9 and 10, exactly the hand count,
  each on the right alliance.
- **Score**: 20 per tip plus 2 per made shot since that alliance's last tip (a tip empties the CELL). Within 6, 31
  and 14 points of the claimed totals; the rest is LEAVE, PARK and other points the video does not show. Reading the
  balls left in the CELL from its pixels instead gave 184, 186 and 202 (63 points off in total, against 51).

### Accuracy per robot

| Video | Hand | App, v0.5 | App, v0.9.0 | Another team's overlay (same Calamari video, at 2:41) |
|---|---|---|---|---|
| Calamari | 82 shots, 71 made, 11 missed, 87% | 75, 53 made, 22 missed, 71% | 81, 56 made, 25 missed, 69% | 64 shots, 16 made, 5 bounce, 20 missed, 23 unknown, 39% |
| Dragatrons | 84, 82 made, 2 missed, 98% | 76, 64 made, 12 missed, 84% | 73, 68 made, 5 missed, 93% | - |
| 16010 (through a net) | 89, 86 made, 0 missed | 63, 33 made, 30 missed, 52% | 59, 29 made, 30 missed, 49% | - |

Most shots are found; made shots called missed is the main error (the blue CELL behind the raised red one on
Calamari's HIVE, the net on 16010's).

**Tried, not kept: a flight lost while still rising is "unknown", not missed.** Many of Calamari's misses end at
their highest point (tracking lost behind the HIVE frame). On the 366 hand-labelled shots (20 matches, detector
v0.9.0, labelled CELL boxes), the engine's miss calls on matched shots were:

| Engine miss, and the flight... | Really made | Really missed |
|---|---:|---:|
| ended still rising | 18 | 15 |
| fell before it was lost | 4 | 7 |

Calling the rising ones unknown would make miss calls 64% right instead of 50%, but accuracy over those matched
shots would read 95% against a true 72% (82% now), because made calls have false positives too. It helps
high-accuracy solo runs and hurts matches, so the engine is unchanged.

## Still wrong

- **Four robots in a one-robot video.** The robot table always has R1, R2, B1 and B2; on the solo videos the other
  slots pick up people and field parts (blue slots "seen" 14-18 s on Dragatrons, where only a red robot plays), and
  16010's red robot is filed as blue (its bumpers are not readable through the net).
- **Calamari's points split between alliances**: 25 of its made shots go to the red CELL that sits in front of the
  blue one it scores in.
- **CPU time**: 44 minutes for 2:52 of 60 fps video.

## Tried, not kept: three ideas from Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) (FRC Team 2102, AGPL-3.0 like this project) tracks shots
with three ideas the engine here lacks. I built two of them, gravity and back-trace, in `analytics/engine.py` behind
flags (branch `claude/parallax-experiment`, commit 3fcb449, adapted with the line "Copyright (C) 2026 Nick Foote, FRC
Team 2102") and measured them. The third, interlaced half-frames, only helps interlaced video, so I checked for that
first (item 2). I keep a change only if it lowers the error and no robot's count gets worse. I kept none.

**How it was measured.** The app's analysis (detector v0.9.0, cells-v1, 30 frames a second, imgsz 960, CPU) ran on
Calamari and Dragatrons with the detector and CELL outputs recorded; each config then replayed the engine on those
recorded outputs. Two independent detector passes were byte-identical, and each config replayed twice gave identical
results, so run-to-run noise on the CPU was zero in two runs. Full g and both back-trace variants also ran on the 20
hand-labeled matches (366 shots, four robots each, `score_labels.py --label-cells`).

The "Engine now" row is the current engine replayed on these recordings. It gives Calamari 79 / 56 / 23, not the
81 / 56 / 25 in the per-robot table above, which came from an earlier full app run (I did not find why the two
differ); Dragatrons is 73 / 68 / 5 in both. Every config below is compared with this row.

| Config | Calamari shots / made / missed (error) | Dragatrons shots / made / missed (error) |
|---|---|---|
| Hand | 82 / 71 / 11 | 84 / 82 / 2 |
| Engine now | 79 / 56 / 23 (30) | 73 / 68 / 5 (28) |
| Gravity, full g | 74 / 45 / 29 (52) | 66 / 58 / 8 (48) |
| Gravity, g / 2 | 77 / 52 / 25 (38) | 68 / 62 / 6 (40) |
| Gravity, g / 4 | 81 / 54 / 27 (34) | 74 / 69 / 5 (26) |
| Back-trace (either variant below) | 79 / 56 / 23 (30) | 73 / 68 / 5 (28) |

Counts are every shot in the video, whatever robot it is credited to. Error = the absolute differences from the hand
count in shots, made and missed, added up.

1. **Gravity in the ball tracker.** The next position of an airborne ball follows a parabola (vertical image position
   y' = y + vy·dt + g·dt²/2) instead of a straight line, with g converted to pixels per second² using the ball's
   apparent diameter as the scale. With full g, single flights do last longer (median points per flight on Calamari: 9
   to 11), but, for example, in the 67.7 s volley on Calamari the three made shots were lost and short "missed"
   flights appeared. I think (not measured) the curved prediction links the wrong balls in volleys. None of full g,
   g / 2 or g / 4 improves both videos (g / 4 helps Dragatrons by 2 and hurts Calamari by 4). On the labeled matches
   (full g only), shot recall goes from 0.667 to 0.672 and made recall from 0.558 to 0.555.
2. **Interlaced half-frames.** Not built: none of the seven videos I checked is interlaced. FFmpeg's `idet` found no
   top- or bottom-field-first frames in Calamari, Dragatrons, 16010 or the four matches under "Four more unseen events"
   below. Parallax's own comb vote found 0 interlaced frames in about 1,200 frame pairs sampled across six of them (not
   16010). All seven are progressive YouTube downloads. I did not check the 20 labeled matches.
3. **Back-tracing a shot to its launcher.** Each flight is traced back along its parabola to the robot whose top edge
   it passes closest to; a teammate almost as close leaves the shot uncredited and counted as ambiguous. I ran it two
   ways: only for shots where no robot held the ball just before the launch, and for every shot. Both variants gave
   identical solo results. They moved one Calamari shot from no robot to B1 and swapped two Dragatrons shots between
   R1 and R2 (the engine's robot slots; one each way), so the totals above do not change. On the labeled matches, with
   the alliance taken from the credited robot, the 186 matched shots with a labeled shooter alliance read:

   | Config | Right alliance | Wrong alliance | No robot | Ambiguous |
   |---|---:|---:|---:|---:|
   | Engine now | 54 | 26 | 106 | 0 |
   | Back-trace when no robot held the ball | 88 | 57 | 37 | 4 |
   | Back-trace always | 87 | 55 | 37 | 7 |

   Of the 69 shots that had no robot, back-trace when no robot held the ball gives 34 to the right alliance, 31 to the
   wrong one and leaves 4 ambiguous: no better than guessing between two alliances, and wrong-alliance credits more
   than double. Back-tracing every shot is no better than back-tracing only those (87 right, 55 wrong, against 88 and
   57). I did not measure why; one guess is that many of these launches happen out of sight, behind the HIVE or
   another robot. The app takes a shot's alliance from the CELL it lands in, which this does not change.

## Trajectories on the video

- `analytics/annotate.py` draws an analysed match: thin rings sized to each ball (no class labels), robots with
  corner brackets and a short tag, each shot's arc from its release point (green made, orange-red missed, grey
  unknown, with a ring or cross where it ended) and a per-robot panel: shots, made, missed, unknown, accuracy
  (made / (made + missed)) and cycle time (median time between the starts of its volleys; shots within 1.5 s are one
  volley).
- The live tracking picture on Analyse video uses it, with the arcs of the last few seconds.
- Each robot card on Match results gives shots, made, missed, unknown, accuracy and cycle time, and the shot map marks
  every release point.
- `scripts/analytics/render_trajectory_video.py VIDEO RESULT.json DETECTOR OUT.mp4 --start S --end S` renders a clip
  of an analysed match with all of it.

## Unseen meet: USWASAM2

Four qualification matches from a meet the detector never trained on went through the app from a pasted link
(`scripts/e2e_video_pass.py run URL`, v0.5 detector, CPU). The app has no PARK reading, so the target below is the
official score without penalties and without the 10 endgame points each alliance got.

The overlay's live score shows a tip when it happens but not the balls still sitting in a CELL at the buzzer. Those
balls are worth 2 points each, so the app now adds 2 points per made shot after the alliance's last tip, up to 6
(a full CELL tips), counted up to 3 s past the end of the match clock.

| Match | Official | Target (no pen, no endgame) | Official tips | App tips | App before | Balls added | App now |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q5 red | 55 | 45 | 1 | 1 | 31 | 6 | 43 |
| Q5 blue | 241 | 206 | 9 | 9 | 193 | 6 | 205 |
| Q12 red | 212 | 182 | 8 | 8 | 196 | 3 | 202 |
| Q12 blue | 95 | 85 | 3 | 3 | 76 | 6 | 88 |
| Q17 red | 49 | 39 | 1 | 1 | 33 | 6 | 45 |
| Q17 blue | 209 | 199 | 9 | 8 | 176 | 6 | 188 |
| Q19 red | 194 | 184 | 8 | 8 | 176 | 4 | 184 |
| Q19 blue | 73 | 63 | 2 | 2 | 51 | 6 | 63 |

Total error against the target: 99 points before, 43 now (Q5, Q17 and Q19: 76 to 20; Q12: 23 to 23). Q12 red is
the one alliance that ends above its target: its overlay read 196 with 12 s left, and that includes the 20 foul points
blue gave away. Without them it is 176, and the 3 balls the app counts in red's CELL make 182, exactly the target. Tips
are exact in 7 of 8; Q17 blue's overlay missed one (the HIVE pose found all 9). Q12's download crashed the app twice
partway into the AV1 stream; the same download ran cleanly outside the app and on the third app run, so the crash
is intermittent and not yet explained.

### Four more unseen events

Single matches cut from the livestreams of four events that are in no training or label set (`yt-dlp
--download-sections`), each opened in the app as a video file. CAONNYQ M1 was planned too; its stream is no longer
on YouTube.

| Match | Official | Target | Official tips | App tips | App before | Balls added | App now |
|---|---:|---:|---:|---:|---:|---:|---:|
| USARBEQ Q7 red | 47 | 37 | 1 | 0 | 3 | 6 | 15 |
| USARBEQ Q7 blue | 121 | 111 | 4 | 4 | 96 | 6 | 108 |
| USARBEQ Q19 red | 123 | 113 | 5 | 5 | 111 | 0 | 111 |
| USARBEQ Q19 blue | 74 | 64 | 2 | 2 | 56 | 6 | 68 |
| NLRON Q13 red | 63 | 53 | 2 | 2 | 48 | 5 | 58 |
| NLRON Q13 blue | 114 | 104 | 4 | 4 | 96 | 5 | 106 |
| USALORQ Q7 red | 88 | 78 | 3 | 3 | 63 | 0 | 63 |
| USALORQ Q7 blue | 80 | 70 | 3 | 3 | 68 | 0 | 68 |

Error 89 points before, 55 now; no alliance got worse. Over all eight unseen matches: 188 before, 98 now. The
largest miss left is USARBEQ Q7 red: the overlay read 3 points and no tip, against 37 and one tip official, so the
live score band was misread there, which the CELL count cannot fix. USALORQ Q7 is under on both sides with no
balls found after the last tips.
