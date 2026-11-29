# HIVE CELL box labeling guide

Goal: tight boxes around every HIVE CELL in a few frames per clip. These are training data for a small CELL
detector, so a missed CELL or a loose box teaches it the wrong thing. Be complete and tight.

## What a CELL is

The HIVE has see-through house-shaped CELLs:
- a pentagon with a roof;
- framed in red or blue tubing;
- scored balls rest in a row along the bottom.

Some HIVEs have one red and one blue CELL side by side. Others are stacked, with an upper and a lower CELL of each
colour; a CELL can also be raised, tilted mid-tip, or swung to the front. Label every CELL you can see.

## Tools (run from `C:\Users\mksus\Documents\Codex\2026-11-12\read\work\control-vision`)

Python: `../train-gpu-venv/Scripts/python.exe`. Use the Bash tool with paths like /c/Users/...

1. Full frame with a 100 px grid in clip pixels (shown at 2/3 size; the grid labels are clip pixels):
   `PY scripts/analytics/frame_gen.py overview CLIP OUT.jpg --t T`
2. Zoomed region with a 20 px grid, to read edges precisely:
   `PY scripts/analytics/frame_gen.py overview CLIP OUT.jpg --t T --zoom x0,y0,x1,y1`
3. Check your boxes: draw them on the zoomed view and look at the result.
   `... --zoom x0,y0,x1,y1 --box red,x0,y0,x1,y1 --box blue,x0,y0,x1,y1`

   Fix any box whose edge is more than about 5 px off the outer edge of the tubing. Always do this check.

## Box rules

- Tight around the outer edge of the coloured tubing, roof peak included.
- The box covers the whole CELL even if part of it is hidden behind a person, a sign or a pole. Estimate the hidden
  edge and set `"occluded": true`.
- If a CELL is more than about half hidden, or you can't tell where it is, still record it, with
  `"occluded": true` and `"unsure": true`. It is used only to avoid teaching the detector "no CELL here".
- Don't box a CELL frame lying on the field or the score overlay graphics.
- `level`: `upper`, `lower`, `single` or `moving` (tipping or swinging).

## Output

One JSON per clip, at the path you are given:

```json
{"event": "...", "label": "...", "size": [W, H],
 "frames": [{"t": 45, "cells": [{"colour": "red", "level": "single", "box": [x0, y0, x1, y1],
                                 "occluded": false, "unsure": false}]}],
 "notes": "camera, anything odd"}
```

Label every requested time. If a frame shows no HIVE (replay, crowd shot, black frame), give it
`"cells": []` and `"no_hive": true`.
