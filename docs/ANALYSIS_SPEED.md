# Analysis speed (Dec 3, 2026)

"Make it faster to analyse." A 2-minute match, the main use case, now takes **about a minute on the RTX 4050 laptop
GPU** (it took about 2 minutes), and the shots, made/missed, tips, score timeline and robot names it finds are the
same as before within the run-to-run noise. On a laptop CPU a 60 fps match is **about twice as fast**. This page has
the profile, what changed, the times before and after, and the accuracy comparison.

## How it was measured

- **Machine:** Windows 11 laptop, RTX 4050 Laptop GPU (6 GB), 16 logical CPU cores. The GPU is shared with other
  work, so the timings below were taken with the GPU otherwise idle; a busy GPU makes everything slower.
- **Models:** as the app finds them (`app/model_finder.py`): detector `biobuzz-0.6.0-s960` (FP16 on CUDA), CELL
  model `cells-v1`, score overlay OCR (RapidOCR on onnxruntime). imgsz 960.
- **Code:** "before" is `main` at `35649d0` (with the robot identity repair of PR #56); "after" is this branch.
- **Clips:** USIAWINBM1 Q12 (1080p60 H.264, 4:08; its 0:20-2:20 is "the 2-minute match"), USIADAIM2 Q17 (1080p30
  **AV1**, the format YouTube serves most matches in: 40 of the 54 match clips on this laptop are AV1), and a 15 s
  4K60 H.264 clip made from Q12 (the `scripts/e2e_video_pass.py` recipe).
- **Driver:** `analyze_video` (the app's own analysis, Qt-free) with each stage timed by wrapping its functions;
  the wrappers cost well under 1 %. GPU times include loading the models and warming up CUDA (about 5 s).

## Profile before (where the time went)

The whole 4:08 Q12 stream clip, every frame (14,881 frames), 260 s on an idle GPU:

| Stage | Time | Share | Notes |
|---|---:|---:|---|
| Detector (`yolo.predict`, batch 8, FP16) | 124 s | 48 % | 8.3 ms a frame: preprocess ~3, GPU ~5, postprocess ~2 |
| Decoding (`cap.grab` + `retrieve`) | 64 s | 25 % | 4.3 ms a frame, on the same thread as the detector |
| Score overlay OCR (once a second) | 21 s | 8 % | 5 text reads a sample, 0.1-0.4 s |
| Finding the picture inside the frame (`overlay.content_view`) | 12 s | 5 % | numpy float64 mean/std of a 1080p frame, 50 ms |
| Shot engine (`MatchAnalyzer.step`, incl. identity signatures) | 12 s | 5 % | |
| Bumper colour per robot box | 9 s | 3 % | |
| CELL model (once a second) | 8 s | 3 % | mostly its first call (CUDA warm-up) |
| Robot identity repair (after the video, `analytics/identity.py`) | 1.4 s | 0.5 % | |
| Robot photos (`snapshots.offer` / `export`) | 1.5 s | 0.6 % | |
| Report, saving | < 0.1 s | – | |

Everything ran one after another on one thread, so the GPU waited while frames were decoded and the overlay was
read. FP16 was really in use (`half=True`; ultralytics 8.4 calls it `quantize=16` and printed a deprecation warning
on every batch). Progress signals to the UI (4 a second) cost nothing measurable.

For AV1 the picture is different: OpenCV decodes AV1 in software at **15-20 ms a frame**, more than the detector,
so decoding set the pace (2-minute AV1 match: 146 s before; even with decoding on its own thread it took 82 s, 77 s
of it decoding).

On the CPU (no GPU) the detector is everything: about 150 ms a 1080p frame, 85-95 % of the time.

## What changed

1. **Decoding runs ahead on its own thread** (`run.Prefetch`): up to about 256 MB of frames (32 at 1080p, 10 at 4K)
   are decoded while the detector works on the last batch. OpenCV and FFmpeg release the GIL, so this really
   overlaps. A decoding error (a cut-off file) still surfaces at the frame where it happened, and Cancel stops the
   thread.
2. **AV1 is decoded by FFmpeg** (`analytics/decode.py`): the copy the app already ships (`imageio-ffmpeg`), piped as
   raw BGR frames, using the GPU's AV1 decoder when there is one (`-hwaccel auto`). Frames are **pixel-identical** to
   OpenCV's (FFmpeg is told to use the BT.601 matrix OpenCV uses: mean difference 0.00 on match clips) with the same
   frame numbers and times; frames skipped at a stride are dropped inside FFmpeg (`select`) and never converted. Only
   AV1 files without a rotation flag take this path; H.264 (cameras, streams) and the rest decode in OpenCV fast
   enough. When FFmpeg is missing or produces nothing the analysis uses OpenCV as before
   (`CONTROL_VISION_DECODER=opencv` forces it). 1080p AV1 decodes about 2-3x faster.
3. **The score overlay is read on a worker thread** while the detector runs. Readings are used in order and the
   "no overlay here, stop looking" rule sees them in the same order, so the overlay result is the same as reading
   them one by one. `content_view` uses OpenCV reductions (3x faster; same rows and columns, to 0.01 levels).
4. **Frames are shrunk to the detector's input size on the decoding thread** (`detect.shrink_for_model`: the same
   bilinear resize ultralytics does) and boxes are scaled back to full-frame pixels: identical boxes, about 2 ms a
   frame less on the thread that feeds the GPU.
5. **Batch 16 on CUDA** (8 before; still 8 on the CPU): about 15 % less per frame on the GPU. FP16 is passed as
   `quantize=16`, so there is no warning per batch.
6. **Balanced speed: 30 frames a second.** A 60 fps stream is analysed at every 2nd frame
   (`AnalysisOptions.target_fps = 30`); 30 fps video is still analysed whole. The engine was already built for this
   (speeds are measured over at least 0.06 s because many 60 fps streams repeat frames, and the robot identity repair
   was tuned on 60 fps clips read at 30 fps). The one rule that counted frames rather than time, "the last 4 points of
   a flight decide made or missed", now covers the same stretch of time at any stride (`report.tail_points`: the last
   2 points at every 2nd frame). With 4 points at every 2nd frame, made-shot precision on 60 fps clips dropped
   0.569 → 0.532; with 2 it is 0.550.
7. **Honest progress:** the progress line says how far it is and how long is left, from the rate measured after the
   first batch (warm-up excluded): "1:10 of 2:30 · about 40 s left".

Not done, and why:

- **TensorRT / ONNX:** ONNX Runtime on the CPU was only about 10 % faster than PyTorch for this model, and exporting
  needs the `onnx` package the app does not ship; TensorRT would need an engine built per GPU on the user's machine.
  Not worth the risk for the gain.
- **GPU (D3D11) decoding of H.264 through OpenCV:** slower than software at 1080p (9-10 ms against 4 ms a frame: the
  copy back to memory costs more than the decode).
- **Running the CELL model or the OCR less often:** they cost little once off the detector's thread, and the score
  timeline and tip times come from them.
- **A lower detector resolution:** balls are a few pixels wide; not tried as a default.

## Speed setting

Analysis settings → **Speed** (`app/analysis.py SPEEDS`), saved for the app:

| Setting | What it does | When to use |
|---|---|---|
| **Balanced (recommended)**, the default | 30 frames a second: every 2nd frame of 60 fps video, every frame of 30 fps | always |
| Every frame | every frame (the old default) | to compare, or for unusual footage |
| Fastest | 15 frames a second; misses some quick shots | a computer without a GPU, when a rough look is enough |

Settings saved before this change: "every frame" (the old default) becomes Balanced; "every 2nd/3rd frame" (a choice
to go faster) becomes Fastest.

## Times before and after

GPU (RTX 4050 laptop, idle). Whole `analyze_video` call, model loading and CUDA warm-up included:

| Video | Before | After (Balanced) | Speed-up |
|---|---:|---:|---:|
| **2-minute match**, 1080p60 H.264 (Q12 0:20-2:20) | 126 s (1.05× its length) | **55 s (0.46×)** | 2.3× |
| same, after, Every frame (before changes 2 and 4) | – | 95 s (0.79×) | 1.3× |
| **Whole 4:08 stream clip**, 1080p60 H.264 (Q12) | 260 s | **102 s (0.41×)** | 2.5× |
| 2-minute match, 1080p30 AV1 (DAIM2 Q17 0:20-2:20) | 146 s | **65 s (0.55×)** | 2.2× |
| 15 s of 4K60 H.264 | 36 s | 16 s | 2.2× |

The labelled windows tell the same story over many clips: 91 windows (1,550 s of video, each run on its own with its
own start-up) took 910 s after, against 4,418 s before (the before run shared the GPU with another run for
part of the time, so that ratio overstates the gain; the like-for-like numbers are in the table above).

CPU only (the app's CPU build: torch CPU; 20 s parts, the 2-minute figure is 6× that):

| Video | Before | After (Balanced) | 2-minute match, before → after |
|---|---:|---:|---:|
| 1080p60 H.264 (Q12 1:00-1:20) | 209 s (10.5×) | 98 s (4.9×) | 21 min → 10 min |
| 1080p30 AV1 (DAIM2 Q17 1:00-1:20) | 109 s (5.5×) | 99 s (5.0×) | 11 min → 10 min |

On the CPU the detector is 85-95 % of the time, so only looking at fewer frames helps much there: Balanced halves
60 fps video, and Fastest halves it again.

## Accuracy before and after

**Labelled shots.** All 20 hand-labelled matches (`docs/shot_labels`: 91 windows, 366 labelled shots, 274 of them
made): each window was analysed with the real pipeline (detector, tracker, CELL model, overlay, identity repair) from
4 s before to 2 s after it, and scored like `scripts/analytics/score_labels.py` (one-to-one by launch time within
0.8 s).

| Run | Shots found (recall) | Precision | Made shots found (made recall) | Made precision | Alliance right |
|---|---:|---:|---:|---:|---:|
| Before (`main`, every frame) | 243 of 366 (0.664) | 0.659 | 158 of 274 (0.577) | 0.608 | 0.825 |
| After, Every frame | 243 (0.664) | 0.659 | 158 (0.577) | 0.605 | 0.825 |
| **After, Balanced (default)** | **242 (0.661)** | **0.663** | **158 (0.577)** | **0.594** | **0.822** |
| After, Fastest | 227 (0.620) | 0.639 | 142 (0.518) | 0.546 | 0.860 |

Made precision is the share of flights the app called made that a person also saw go in; "alliance right" is over
matched shots whose shooter's alliance was labelled.

- **Every frame** on the new code gives the same answer as before (491 of 492 shots at the same time, with the same
  outcome and alliance; the one difference is FP16 batch-size noise). So the threads, the FFmpeg decoder, shrinking
  ahead and batch 16 change nothing.
- **30 fps video** is analysed whole in Balanced, so it is unchanged (173 of 174 shots identical; the same noise).
- **60 fps video at 30 frames a second** (45 windows, 206 labelled shots): one labelled shot fewer found (recall
  0.806 → 0.801), the same made shots found (99 of 140), and 6 more flights called made (made precision 0.569 →
  0.550).
- **Fastest** loses real shots (recall 0.664 → 0.620, made recall 0.577 → 0.518): a setting, not the default.

**Score and tips.** In all 91 windows the final score and the number of tips are the same in every setting. On whole
videos: Q12 (4:08) scores 36-28 with tips at 0:39 (red) and 2:55 (blue) and the same score timeline step for step,
before and after. Its shot list (the stream clip has no labels) goes from 35 to 30 shots: 28 at the same time, 25 of them with the same alliance and 25 with the same outcome, 7 → 8 made. DAIM2 Q17 (2 min, 30 fps) scores 31-96 with 5 tips at the same seconds and all 54 shots the same.

**Robot paths and names.** Robot identity was scored against the labelled identity fixtures
(`scripts/analytics/identity_eval.py`, `tests/fixtures/robot_identity`) on the two 60 fps labelled clips, every frame
against every 2nd frame:

| Clip | ID accuracy, every frame | ID accuracy, Balanced |
|---|---:|---:|
| AUBRQ1 Q9 | 0.904 | 0.888 |
| USMIBEQ Q23 | 0.499 | 0.711 |

The repair was tuned on clips read at 30 frames a second, and on average it keeps robots apart better there. The
30 fps fixtures are analysed the same way in both settings. Which robot a shot is credited to can still change
between runs: on the Q12 stream clip (no identity labels) only 6 of the 28 shots found by both runs carry the
same robot name (alliance: 25 of 28), with 2-minute Q12 at 18 of 22 and DAIM2 Q17 at 54 of 54. Names follow the
identity repair, which is sensitive to small changes in the detections on hard clips (docs/ROBOT_TRACKING.md,
"What is still wrong").

## Re-running

```
python -m control_vision.analytics.run VIDEO DETECTOR [CELL] --start 20 --end 140 --target-fps 30   # one run, timed
python scripts/analytics/identity_dump.py CLIP OUT/NAME --detector best.pt --stride 1|2              # identity
python scripts/analytics/identity_eval.py score OUT/NAME
```

The per-window accuracy runs called `analyze_video` on each labelled window and matched shots with
`score_labels.match`; the stage timings wrapped `analyze_video`'s functions with timers (scratch scripts, not kept).

Tests (no GPU, no network): `tests/test_video_analysis.py`: the frame step from the frame rate, decoding ahead and
its errors, the overlay read in order and its give-up rule, frames shrunk ahead, FFmpeg frames equal to OpenCV's and
the fallback, the speed settings and old saved ones, the flight-end span at a stride, the time-left wording.
