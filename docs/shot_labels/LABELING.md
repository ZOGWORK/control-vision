# Shot labeling guide (FTC BIOBUZZ match video)

Goal: list every shot in the given time windows, by looking at frames. These labels are ground truth for testing an
automatic shot detector, so label only what you see. Do not guess from scores.

## Game facts

- Balls: POLLEN is yellow, 2.8 in. NECTAR is red or blue, 3.6 in.
- The HIVE is a raised structure near one side of the field. It has two see-through house-shaped CELLs: a red-framed
  one and a blue-framed one. Robots shoot balls up into a CELL, and scored balls collect in a row at the bottom of
  that CELL. When a CELL is full it TIPS: the cell lifts or tilts and dumps. The on-screen counter "N /4" then goes up.
- Robots have red or blue bumpers, which give their alliance. Each alliance has 2 robots.

## Tools (run from `C:\Users\mksus\Documents\Codex\2026-11-12\read\work\control-vision`)

Python: `../train-gpu-venv/Scripts/python.exe`

1. Overview frame with a 100 px grid in full-resolution (1920x1080) coordinates. The image is shown at 2/3 size.
   The grid labels are full-res values.
   `../train-gpu-venv/Scripts/python.exe scripts/analytics/frame_gen.py overview CLIP OUT.jpg --t T`
2. Choose a crop `x0,y0,x1,y1` in full-res pixels:
   - Include both HIVE CELLs.
   - Include as much of the field in front of the HIVE as fits, so shooters are visible.
   - Use about 4:3 aspect, 640-900 px wide.
   - Keep it off the score overlay band.
   Check it on one page. If you can't see balls in flight, try a tighter crop.
3. Contact-sheet pages: 4 columns, one tile every 0.25 s, 4 s per page. The timestamp (in clip seconds) is at each
   tile's top-left.
   `../train-gpu-venv/Scripts/python.exe scripts/analytics/frame_gen.py pages CLIP OUTDIR --crop x0,y0,x1,y1 --win t0,t1 [--win t0,t1 ...]`
   It prints the page paths. Look at every page with the Read tool, in time order.

Put all images under the scratch directory you are given, not in the repo.

### Tips from the pilot (read these)

- `--step` sets the tile spacing and `--page` sets the seconds per page.
  - Use `--step 0.0667 --page 1` (every 2nd frame) to separate the balls in a volley, after the 0.25 s pages show
    one.
  - Tight crops on a single CELL (e.g. 200 px around it) at a few times are the fastest way to count its ball row
    before and after a burst.
- Stacked HIVEs: a CELL can sit above the normal one, and the upper and lower CELLs can swap when one tips. Set the
  crop top high enough (often near y=0) to see the raised CELL. Auto-period scoring often goes into the raised CELL.
- If a robot under or behind the HIVE shoots up out of frame, set `t` to the first tile where the ball is visible.
  Add `"launch_hidden": true`.
- Not shots:
  - a ball bouncing on after a miss;
  - balls dumped when a CELL tips;
  - balls a robot drops or pushes along the floor.
- Shooter alliance:
  - If the bumpers can't be read but the other robots rule an alliance out, give the alliance and add
    `"alliance_by": "elimination"`.
  - Otherwise use `unknown`.
- If you can't tell which ball of a volley missed, still give each ball its own entry and mark the guessed ones
  `conf: low`. The per-window CELL counts are the check that matters most.

## What counts as a shot

A ball leaving a robot through the air on purpose, toward the HIVE or anywhere else. A ball pushed or carried along
the floor is not a shot. A burst of several balls is several shots: label each ball you can separate. If you
can't separate them, use one entry with `"count": N`.

For each shot record:

- `t`: the time of the first tile where the ball is clearly in the air, leaving the robot.
- `t_end`: the time it enters a CELL, lands, or is lost from view.
- `ball`: `pollen`, `red_nectar` or `blue_nectar`.
- `outcome`:
  - `red_cell` or `blue_cell`: the ball ends inside that CELL. Check that the CELL's ball row grew.
  - `miss`: it hit the frame or bounced out, or landed on the field.
  - `unclear`
- `shooter_alliance`: `red`, `blue` or `unknown`, from the bumper colour of the robot it came from.
- `shooter_where`: a few words, e.g. "robot lower-right of crop, near red tape".
- `count`: 1 unless it is a merged burst.
- `conf`: `high` or `low`.

Also record `cells`: the box of every HIVE CELL in full-res pixels. Read it off the overview grid. Some HIVEs have
stacked CELLs, an upper and a lower pair; record each one. Give each its colour, its level (`upper`, `lower` or
`single`) and the time of the overview frame you measured it on.

Also record:

- CELL tips you see (`tips_seen`: time and cell colour).
- For each window, the ball count in each CELL at the start and at the end (`cell_counts`), if you can count them.

## Output

Write JSON to the output path you are given:

```json
{"event": "...", "label": "...", "crop": [x0, y0, x1, y1],
 "windows": [[t0, t1], ...],
 "shots": [{"t": 108.4, "t_end": 109.0, "ball": "pollen", "outcome": "red_cell", "shooter_alliance": "red",
            "shooter_where": "...", "count": 1, "conf": "high"}],
 "cells": [{"colour": "red", "level": "single", "box": [x0, y0, x1, y1], "t": 60}],
 "tips_seen": [{"t": 116.0, "cell": "red"}],
 "cell_counts": [{"window": [t0, t1], "red_start": 4, "red_end": 9, "blue_start": 3, "blue_end": 3}],
 "notes": "visibility problems, camera moves, anything odd"}
```

`windows` lists only the windows you actually labeled, control window included. An empty `shots` list for a window
is a valid label. It means you saw no shots there.
