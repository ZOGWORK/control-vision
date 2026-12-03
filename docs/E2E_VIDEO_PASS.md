# End-to-end video pass (Dec 2, 2026)

An acceptance pass of the main path, "video in, analysis out", on `main` at `53b5b1c`: every kind of file a team is
likely to drop on the app, through the real window with the real models, and what the person sees. Bugs found were
fixed in the same PR; this page records the matrix before and after.

## How it was run

- **Driver:** `scripts/e2e_video_pass.py run VIDEO WORK_DIR` builds the real `MainWindow` offscreen and does what a
  person does: Home → **Analyse a video** → choose the file → **Analyse** (straight away, while the field finder runs)
  → results saved → the project closed and opened again in a new window → the analysis and the field corners checked.
  Modal dialogs are recorded instead of shown, so a dialog cannot hang the run. One process per input.
- **Models:** found by `app/model_finder.py` as the app finds them: detector `biobuzz-0.6.0-s960`, CELL model
  `cells-v1`, field-corner model `control-vision-field-v1`. Every frame (speed "Every frame"), imgsz 960.
- **Machine:** Windows 11, RTX 4050 Laptop GPU (shared with another training job during the run, so times are
  upper bounds), no `ffprobe` on PATH: metadata came from OpenCV, as in the packaged app (it ships `imageio-ffmpeg`,
  which has `ffmpeg` but not `ffprobe`).
- **Inputs:** a real stream clip, USIAWINBM1 Q12 (1080p60 H.264, 4:08, Winterberry Waverly League Meet, official
  final 53–39), and variants derived from its 1:10–1:40 (`scripts/e2e_video_pass.py make` has every FFmpeg recipe).
  Media stays outside the repository.
- **Time** is from choosing the file to the results on screen, model loading included; **Analysis** is the analysis
  alone.

"Worked" means: the results opened, they were saved in the project, and after reopening the project the same
analysis (and the field corners, when found) came back. "Rejected" means the file was refused before anything was
made, with the message shown.

## Results

### Main (before the fixes)

| Input | What it is | Result | Time | Analysis | Field | Score (source) | Shots made/missed | What the person saw |
|---|---|---|---|---|---|---|---|---|
| seg30.mp4 | 30 s stream cut, 1080p60 H.264 | worked | 162 s | 92 s | found | 36–8 (overlay) | 1/8 | – |
| seg30_h264.mov | same, MOV | worked | 155 s | 106 s | found | 36–8 (overlay) | 1/8 | – |
| seg30_hevc.mov | same, HEVC in MOV (hvc1) | worked | 165 s | 114 s | found | 36–8 (overlay) | 1/7 | – |
| seg30.mkv | same, MKV | worked | 158 s | 98 s | found | 36–8 (overlay) | 1/8 | – |
| seg10.webm | 10 s VP9 WebM | worked | 66 s | 29 s | found | 36–8 (overlay) | 1/3 | – |
| with_audio.mp4 | with an AAC track | worked | 103 s | 73 s | found | 36–8 (overlay) | 1/8 | – |
| seg_720p30.mp4 | 720p 30 fps | worked | 175 s | 63 s | found | 36–8 (overlay) | 3/7 | – |
| seg_4k60_60mbps.mp4 | 15 s 4K60 at 60 Mb/s | worked | 130 s | 96 s | found | 36–8 (overlay) | 1/3 | – (decodes at ~9 fps: 4K is slow) |
| seg_vfr.mp4 | variable frame rate (a third of frames dropped, timestamps kept) | worked | 79 s | 46 s | found | 36–8 (overlay) | 3/8 | – (shot times within 0.03 s of the CFR file) |
| phone_vertical_upright.mp4 | portrait 1080×1920, stream letterboxed in it | worked | 137 s | 84 s | found | 36–8 (overlay) | 3/7 | **wrong:** "Resolution is 1080×1920; 1280×720 or higher is recommended." |
| phone_landscape_rot180.mov | landscape phone upside down, 180° rotation flag | worked | 146 s | 100 s | found | 36–8 (overlay) | 1/7 | – (OpenCV applies the flag) |
| phone_portrait_displayed_upside_down.mp4 | 90° flag on a picture stored the wrong way (plays upside down everywhere) | worked | 215 s | 150 s | unsure → 4 clicks | 0–0 (misread) | 6/1 | **wrong:** the video itself is upside down; also the low-resolution warning |
| screen_recording.mp4 | the stream in a window: title bar, side panel, letterbox, 30 fps | worked | 55 s | 28 s | found | **0–8 (estimate)** | 4/5 | **wrong:** the score overlay was in the picture but not found, so the score was estimated |
| livestream_cut_copy.mp4 | 40 s stream-copy cut from a non-keyframe | worked | 130 s | 93 s | found | 36–8 (overlay) | 2/13 | – |
| practice_2min_no_overlay.mp4 | 2 min, cropped to the field, no overlay, 30 fps | worked | 157 s | 112 s | found | 4–8 (estimate) | 16/6 | – (estimate, as designed) |
| short_6s.mp4 | 6 s | worked | 70 s | 25 s | found | 36–8 (overlay) | 0/1 | – |
| short_2s.mp4 | 2 s | worked | 53 s | 11 s | found | 0–0 (estimate) | 0/0 | – (too short to read the overlay: 5 readings needed) |
| `Matches ünïcode 試合 folder/Q12 finals — Red é.MP4` | spaces, unicode, upper-case extension | worked | 98 s | 66 s | found | 36–8 (overlay) | 1/8 | – |
| Q12.mp4 | the whole 4:08 stream clip | worked | 570 s | 534 s | found | **30–20 (overlay)** | 7/28 | **wrong:** "Q12.mp4 may be truncated…" on load (it is not), and the final score was read off the results screen |
| corrupted_middle.mp4 | bytes scrambled in the middle third | **failed** | 80 s | – | found | – | – | **"decoding stopped at frame 554 of 1800 in C:\Users\…\corrupted_middle.mp4"**; 9 s of good video thrown away |
| truncated_faststart_60pct.mp4 | cut off at 60 % (index at the front, like an interrupted phone recording) | **failed** | 140 s | – | found | – | – | **"decoding stopped at frame 1031 of 1800 in C:\…"**; 17 s of good video thrown away |
| truncated_half.mp4 | cut off at 50 % (index at the end) | rejected | 28 s | – | – | – | – | "Could not read truncated_half.mp4: Could not open video file truncated_half.mp4. Check that the file is readable and ffprobe is installed." **and an empty project made for it** |
| not_a_video.mp4 | a text file named .mp4 | rejected | 13 s | – | – | – | – | same ffprobe message **and an empty project** |
| empty_0_bytes.mp4 | 0 bytes | rejected | 13 s | – | – | – | – | same ffprobe message **and an empty project** |

No input crashed or hung, and no traceback reached the screen. Every reopened project still had its analysis.

### This branch (after the fixes)

Re-run with `scripts/e2e_video_pass.py run` for every input whose path changed; the rest take the same code path
and are unchanged.

| Input | Result | Time | Field | Score (source) | What the person sees now |
|---|---|---|---|---|---|
| not_a_video.mp4 | rejected, **no project made** | 17 s | – | – | "not_a_video.mp4 can't be opened as a video. It may be damaged, not finished copying or downloading, or not a video file." |
| empty_0_bytes.mp4 | rejected, no project made | 9 s | – | – | "empty_0_bytes.mp4 is empty (0 bytes). It may not have finished copying or downloading." |
| truncated_half.mp4 | rejected, no project made | 6 s | – | – | "truncated_half.mp4 can't be opened as a video. It may be damaged, not finished copying or downloading, or not a video file." |
| corrupted_middle.mp4 | **worked** (first 0:09) | 48 s | found | 36–8 (overlay) | Toast: "corrupted_middle.mp4 is damaged after 0:09.2: the analysis covers the part before it." Results: "Analysed 0:00 to 0:09.2 … The video is damaged after that point, so the rest could not be analysed." |
| truncated_faststart_60pct.mp4 | **worked** (first 0:17) | 57 s | found | 36–8 (overlay) | the same, "damaged after 0:17.2" |
| phone_vertical_rot90.mp4 (a correct portrait phone file: picture stored sideways, 90° flag) | worked | 87 s | found | 36–8 (overlay) | no resolution warning |
| seg30.mp4 (Analyse pressed at once, field finder running alongside) | worked | 116 s | found | 36–8 (overlay) | – |
| `Matches ünïcode 試合 folder/Q12 finals — Red é.MP4` | worked | 89 s | found | 36–8 (overlay) | – |
| screen_recording.mp4 | worked | 53 s | found | **36–8 (overlay)** | the score is read from the overlay inside the window |
| Q12.mp4 (whole 4:08 clip) | worked | 432 s | found | **36–28 (overlay)**, the live score at 0:00 | no "may be truncated" warning; the results screen is no longer read as the score |

The time to the results also dropped for every input because the driver now presses Analyse straight away
(as a person would) instead of waiting for the field finder: both run together without trouble.

## Bugs fixed

1. **A file that is not a video got a project anyway.** Choosing it made a project named after it ("Made a project
   for this video: not a video") before the file was checked, leaving an empty project in the library for every bad
   file. The file is now checked first (`MainWindow._readable_video`); the same order is used for a downloaded link
   and a recording.
2. **Unreadable files had a technical message.** "Could not read X: Could not open video file X. Check that the file
   is readable and ffprobe is installed." — the packaged app has no ffprobe, and the name was said twice. Now one
   plain sentence (`app/analysis.unreadable_video_text`), with a separate one for an empty file.
3. **A video damaged or cut off part-way lost the whole run** with "decoding stopped at frame 554 of 1800 in
   C:\…". `analyze_video` now keeps the analysis of what decodes and records `damaged_after_s`; the toast and the
   Results note say where it stops. Any analysis failure that still happens is a plain sentence
   (`app/analysis.analysis_error_text`), never exception text or a full path.
4. **A vertical phone video was called low resolution** ("1080×1920; 1280×720 or higher is recommended"). The rule
   now compares the long and short sides.
5. **A complete stream clip was called truncated on every load** without ffprobe: OpenCV's frame count for the 4:08
   Q12 clip says 4:12. Decoding that stops within 3 % (at least 1 s) of the reported end now just sets the duration.
6. **A stream recorded in a window had its score estimated, not read.** The overlay search looks at the frame edges,
   so a title bar or side panel hid it. The overlay is now looked for in the picture inside flat borders
   (`analytics/overlay.content_view`).
7. **The results screen after a match was read as the live overlay.** Its HIVE row (30–20) became the final score
   of the whole Q12 clip instead of the live 36–28. A red/blue band taller than 300 px (the live band is ~180) is
   not the overlay.
8. **A reopened video said "This video has not been processed. Set up the field and run analysis"** even with its
   analysis saved and shown in Results. It now says the saved analysis is in Results, and a new video says
   "Press Analyse" instead of asking for field setup (there is no calibration gate).

Regression tests: `tests/test_e2e_video_inputs.py` (tiny synthesized videos, stub models, no GPU or network; the
FFmpeg ones skip without `imageio-ffmpeg`).

Screenshots of the changed screens at 1280×800 and 800×600 are in `docs/design/e2e-pass/`:
`analyse-not-a-video-*.png` (the plain message on Analyse video) and `results-cut-off-video-*.png` (the Results
note and toast for a cut-off video).

## Video links

The YouTube path was not run against the network in this pass. It is covered by the stubbed download tests
(`tests/test_video_download.py`, `tests/test_simple_flow.py`: a link pasted on Import or Analyse is downloaded into
the project and analysed; bot checks, private, live, age-restricted, network and disk-full errors each have a plain
message). The downloaded file now goes through the same check as a chosen file before a project is made for it.

## Still open

- **Speed.** Every-frame analysis runs at about 1/3 of real time on the shared RTX 4050 for 1080p60 (a 4:08 clip
  took 9 min) and about 1/6 for 4K60, which decodes slowly. "Every 2nd frame" halves it.
- **Upside-down video.** A file that plays upside down in every player (its rotation flag is wrong) is analysed
  upside down: the field finder is unsure and the overlay is misread. Rare, since phones write the flag correctly.
- **Portrait phone videos of a whole field** are analysed at the detector's 960 px across the long side, so the
  field is small: shots are found but are less often given to a robot. Cropping to the field before detection
  would help.
- **Live overlay totals are below the official total**, by design (PARK and end-of-match counts appear only on the
  results screen; see docs/LIVE_SCORE_ACCURACY.md). Q12's live 36–28 vs official 53–39 is that gap, not a misread.
- **Variable frame rate** is labelled with the average rate. On the VFR test file shot times stayed within 0.03 s;
  a phone that changes its rate a lot over a match could drift further.
