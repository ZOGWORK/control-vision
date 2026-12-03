# Field calibration, found automatically

Control Vision needs the field's four floor corners in every video to put shots and robots on the 12 × 12 ft field
from above. Clicking them is a chore and the old outline finder (`analytics/field_corners.py`) almost never worked on
real footage, because people stand on the near edge and the score overlay covers the near corners. This page covers
the trained **field model** that now finds the corners on every video with no clicks, how it was built, and how well it
does on venues it has never seen.

## What the app does

1. When a video is added (or opened without saved corners) and again after an analysis, the field model runs in the
   background on 5 frames spread over the video and combines them (`control_vision/app/auto_calibration.py`).
2. If its confidence is at least **0.5** the corners are saved with the video (`calibrations.source_json` =
   `{"source": "model", "confidence": …}`) and Field map just works: the top-down map, with the video frame warped
   onto the field under the tiles, and the found outline drawn dashed on the frame with
   **Field found automatically · Adjust**.
3. **Adjust** opens the corners panel with the model's corners already in place. Drag the one that is off and save
   (`source` becomes `"adjusted"`).
4. Below 0.5 nothing is saved. Field map says plainly that the field finder wasn't sure on this video and asks for the
   four corners, with the usual drawing, Undo and Start over.
5. Corners marked or adjusted by hand are never replaced by the model.

Without the model file the app behaves as before (the optional "Mark the corners" prompt), and Field map offers a
one-click download of the published model (`config/model_download.json`, `field_model`: URL, size and sha256,
checked after download, the same pattern as the detection models).

The model is found in this order: `CONTROL_VISION_FIELD_MODEL`, a `*field*.pt` in the models folder
(`%LOCALAPPDATA%/Control Vision/models`), then a developer checkout's `detector-v4/field/release/*.pt`.

## Approach and why

**A YOLO11s pose model with one class, "field", and nine keypoints**: the four floor corners (far left, far right, near
right, near left in image terms), the middle of each edge, and the centre: the 3 × 3 grid of points at 0, 6 and 12 ft.

- A pose network predicts keypoints it cannot see. Labels mark every in-frame point as visible even when a referee
  stands on it, so the model learns where a hidden corner must be from the walls, tiles and flowers around it.
- Nine points instead of four make the fit robust: the app fits a homography to every confident keypoint
  (`analytics/field_model.py`), so a corner below the frame or under the overlay comes out of the other points, and
  the fit's misfit is a confidence signal.
- Corners outside the frame are not labelled (visibility 0) and are recovered by the fit.
- It is small (20 MB, about 0.1 s a frame on a laptop CPU at 640 px, a few seconds per video including reading the frames) and uses the ultralytics stack the app already ships.

**The alternative**, floor segmentation (YOLO11n-seg trained on the same quads clipped to the frame, the whole field
including occluded parts) followed by quadrilateral fitting to the mask (`detector-v4/field/scripts/quadfit.py`), was
trained on the same splits and scored the same way. Results are in the comparison table below. Segmentation has no
corner-order ambiguity, but the quad fit is only as good as the mask's edges, and a mask cut by the frame or by people
leaves the fit underdetermined; the pose model is better on the held-out venues and was kept.

## Labels

All scripts and data are outside the app repo in `detector-v4/field/` (scripts in `scripts/`, data in `dataset/`,
review evidence in `work/`). Nothing from it is committed here except the images in `docs/design/auto-calibration/`.

- **Footage**: 88 match clips on this laptop (`analytics-v1/clips`, `footage-v2/raw`, the Salk sample), 42 venues.
  36 frames sampled per analytics clip, 14 per footage-v2 clip: 2,377 frames.
- **Camera motion**: every sampled frame is registered to its clip's reference frame (ORB + RANSAC homography) and
  clips are grouped by camera view, so one reviewed quad per camera labels every frame of that camera, warped when
  the camera panned or zoomed. The FTC score overlay is identical in every stream, so it is masked out of the
  registration; without the mask a moved camera looked static (found in the first evaluation, fixed, re-labelled).
- **Bootstrap**: SAM 2.1-b prompted with grey-floor points on each clip's temporal-median frame (people and robots
  blur away), masks united and holes filled, then a quadrilateral fitted to the mask by IoU maximisation, corners free
  to leave the frame.
- **Review**: every camera's quad was drawn with the 2 ft tile grid it implies and 3× zooms of each corner, and looked
  at. 19 bootstrap quads were accepted, **19 were redrawn by hand** (on a pixel grid) and 5 cameras were rejected;
  6 more clips were dropped after checking the propagated labels. The full list with reasons is
  `detector-v4/field/work/review_log.csv`. Rejected, and why:
  - USARBEQ: elevated corner view, the near corner under the overlay and two walls behind people.
  - USCANOEBM1: picture-in-picture inset, most frames cut away.
  - USTXNODTQ1: phone corner view, half the field behind a spectator, camera moving.
  - USTXSOMIQ1: two thirds of the field behind spectators.
  - USWAAGM2: corner view, far corners hidden by people and the HIVE.
  - USIADAIM2-Q17: Daisy Newton, grouped by mistake with Daisy Martensdale.
  - USMOKSSTL (5 clips): the St. Louis league hand label was uncertain and did not fit its other meets.
  - 5 venues are marked "uncertain" (corners estimated under the overlay); they stay in training only.
- **Dataset**: **1,750 labelled frames, 75 clips, 36 venues**, split by venue:
  - train 1,144 frames, 21 venues; validation 184 frames, 5 venues (USCALASOS, USMIKEQ, USMOKSKCW, USOHCOH, USWABON);
  - **test 422 frames, 10 held-out venues** (NLRON, USALATQ, USCALAESS, USIACFN, USIADAI, USIAMILK, USMIHOQ,
    USORRON, USTXNONUAM, USWISHQ), chosen for variety: Dutch and Iowa mall venues, very low SoCal stage camera, a
    corner view, a wide-angle tilted camera, high views, and Hartland's zooming stream.
- Labels are machine-proposed and reviewed by eye, not surveyed: on a frame a hand-placed corner is good to a few
  pixels where it is visible and to perhaps 10-20 px where it is under the overlay or behind people. Treat the numbers
  below as approximate, with that noise in them.

## Training

`yolo11s-pose`, 640 px, 120 epochs (early stop at 116), batch 16, `workers=2`, cosine LR, light mosaic, flips with the
keypoint flip map, RTX 4050. Log: `detector-v4/logs/field_train_pose_s_v2.log`, run `detector-v4/field/runs/pose-s-640-v2`.
The evaluation numbers below are from this model, which never saw the validation or test venues.

The **shipped model** (`control-vision-field-v1.pt`) is the same recipe retrained on all 36 venues (train, validation
and test) for 110 epochs, `runs/pose-s-640-all`, since more venues is the best way to cover a new venue. Its numbers
on these venues would no longer be held out, so they are not reported.

## Evaluation on held-out venues

`detector-v4/field/scripts/s06_eval.py` scores the app's own code (`analytics/field_model.py` and, for comparison,
`analytics/field_corners.py`). Per frame:

- **corner error**: distance from each predicted corner to the label, in pixels at 1280 px wide and as a share of the
  frame diagonal;
- **field-point error, in inches on the field**: every 2 ft tile intersection inside the frame (up to 49) is mapped
  from the image to the field with the predicted homography and compared with where it really is. This is the error a
  shot or robot position on the top-down map would have.
- **success**: mean field-point error ≤ 12 in (half a tile) and no visible corner off by more than 5% of the diagonal.

CELL and HIVE detections were looked at as a cross-check, but they sit on the HIVE frame high above the floor, so they
give no floor point to test a floor homography with; the tile intersections from the labels are used instead.

### Test (10 held-out venues, 422 frames)

| | field model, every frame | field model, accepted (conf ≥ 0.5) | old outline finder |
|---|---|---|---|
| frames with a field | 417 of 422 (99%) | 261 of 422 (62%) accepted | 113 of 422 (27%) |
| corner error, mean / 90th pct | 69 px / 145 px | 65 px / 139 px | 160 px / 317 px |
| corner error, % of diagonal, mean / 90th pct | 4.7% / 9.9% | 4.4% / 9.5% | 10.9% / 21.6% |
| field-point error, median / mean / 90th pct | **10.9 in** / 18.4 in / 42.7 in | **8.9 in** / 13.6 in / 24.1 in | 33.5 in / 34.5 in / 47.5 in |
| within 6 in | 11% of frames | 10% of frames | 0% |
| within 12 in (half a tile) | 53% of frames | 67% of accepted frames | 0% |
| success (≤ 12 in and corners ≤ 5%) | 20% of frames | 17% of accepted | 0% |

Per clip, 5 frames combined as the app does: median field-point error 11.0 in, 50% of clips within 12 in.

Per venue (median field-point error, share accepted): NLRON 4.7 in (100%), USORRON 5.8 in (0%), USIAMILK 7.8 in
(100%), USALATQ 8.4 in (78%), USWISHQ 8.4 in (76%), USIACFN 12.3 in (97%), USMIHOQ 20.2 in (91%), USIADAI 24.5 in
(27%), USTXNONUAM 36.7 in (21%), USCALAESS 43.5 in (19%).

### Validation (5 venues, 184 frames; used to pick the accept threshold)

Median field-point error 9.4 in, 59% of frames within 12 in, 86% accepted at 0.5. The old finder: 2% within 12 in.

Accept-threshold sweep, share accepted / share of accepted frames that are a success: 0.3: 99% / 38%; 0.5: 86% / 40%;
0.6: 70% / 45%; 0.7: 43% / 64%; 0.8: 15% / 78%. On test the same sweep is flat (17-21% success at every threshold).

### Segmentation + quad fit (the alternative), test

YOLO11n-seg, 640 px, 80 epochs, same train venues (`runs/seg-n-640-v2`), mask -> quadrilateral by IoU fit:

| | pose model (kept) | segmentation + quad fit |
|---|---|---|
| frames with a field | 99% | 96% |
| corner error, mean / 90th pct | 69 px / 145 px | 129 px / 366 px |
| field-point error, median / 90th pct | 10.9 in / 42.7 in | 14.2 in / 40.9 in |
| within 12 in | 53% | 41% |
| within 6 in | 11% | 6% |

The segmentation's mean field-point error is 115 in: when the mask is cut by the frame edge or by people the fitted quad
can be wildly off, which the pose model's keypoint fit avoids. (Its "success" share, 20%, ties the pose model's
because its errors are more spread; on every error measure it is worse.)

### What this means

- The model finds the field on essentially every held-out frame and its typical error is under half a tile (about
  9-11 in), three times better than the old finder, which found a field on only a quarter of frames and was never
  within half a tile.
- It is not a precise calibration: the tail is long (90th percentile 24-43 in) and on three test venues (a very low
  stage camera, a crowded wide-angle tilted camera, a corner view) it is clearly wrong. That is why the outline is always
  drawn on the frame with **Adjust**: a wrong corner is one drag, not four clicks.
- **The confidence is weak.** On the validation venues higher confidence does mean better corners, but on the test
  venues it barely separates good from bad, and it is sometimes low on venues where the model is right (USORRON). The
  fallback to four clicks therefore triggers on about a third of held-out frames, and an accepted field can still be
  off. Better calibrated confidence needs more labelled venues, which is also the main lever for accuracy.
- With 21 training venues the model generalises from few camera setups; the shipped model has 36. More venues, and
  surveyed rather than eyeballed labels, are the next steps.

## Images

Truth (thin green, from the reviewed labels) and the evaluation model (magenta, with its tile grid) on held-out test
venues:

- good cases: ![good](design/auto-calibration/eval-good.jpg)
- hard cases (occlusion, a mall floor, a low camera, a corner view): ![hard](design/auto-calibration/eval-hard.jpg)
- failures (a zooming stream, a crowded wide-angle camera, a corner view, a very low stage camera):
  ![failures](design/auto-calibration/eval-fail.jpg)

App screenshots with the shipped model on real frames from four test venues (NLRON, USALATQ, USIAMILK found; USORRON unsure, so the 4-click fallback): `docs/design/auto-calibration/*-fieldmap.png`
(Field map, nothing clicked) and `*-adjust.png` (Adjust open, the corners in place). The shipped model was trained on all
36 venues, so these show the app flow, not held-out accuracy; the numbers above come from the evaluation model.

## Model file

- Shipped model: `detector-v4/field/release/control-vision-field-v1.pt` (outside this repo), YOLO11s-pose, imgsz 640,
  trained on all 36 venues (train + val + test, 110 epochs) after the held-out evaluation above was done with
  `runs/pose-s-640-v2`.
- Size 19,763,464 bytes, sha256 `216d202350e286951b4802d2973a57e08cd1daf325cab0c4941438de6276adc3`.
- Published as an asset of the v0.5.0 release:
  https://github.com/ZOGWORK/control-vision/releases/download/v0.5.0/control-vision-field-v1.pt.
  `config/model_download.json` has its URL, size and sha256; Field map offers it as a one-time download when no model
  is found at `CONTROL_VISION_FIELD_MODEL`, in the models folder, or in a `detector-v4/field/release/` checkout next to
  the repo. Before it is downloaded, the Field map works as before (four clicks).

## Reproduce

All with `train-gpu-venv` from `detector-v4/field/scripts`, `python -I -B`: `s01_sample_frames.py`, `s02_motion.py`,
`s02b_groups.py`, `s03_bootstrap.py`, review with `labelview.py` / `pair.py` (quads in `work/manual.json`),
`s03c_assemble.py`, `s04_build_dataset.py`, `s04b_build_seg.py`, `s05_train.py`, then
`FIELD_APP_REPO=<this repo> python -B s06_eval.py <weights> test <out>` and `s07_eval_seg.py`.
