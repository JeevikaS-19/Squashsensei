# Decisions

Format: what, why, alternatives, what would change it.

## D-01 Package layout: `src/squash_sensei/` instead of the architecture doc's `src/ingestion/`
A named package makes imports (`squash_sensei.ingestion...`) and `pip install -e .` work and avoids a generic top-level
`src` name. Subfolders still follow the doc (`ingestion`, later `pose`, `tracking`...). Modules are created only when needed.

## D-02 FFmpeg PTS is the authoritative timeline; OpenCV decodes the pixels
OpenCV's `POS_MSEC` is rounded and its fps is nominal. FFmpeg's `showinfo` gives the integer PTS of every frame, kept
in the stream time base and converted with exact fractions. `-fps_mode passthrough` stops FFmpeg duplicating or dropping
frames. Fallbacks (OpenCV ms, then nominal fps) exist but are reported as `TIMESTAMP_SOURCE_FALLBACK`.
Alternative: PyAV (single library, exact PTS) is a reasonable later swap; not needed yet.

## D-03 No `ffprobe` dependency
It is not installed on this machine (only `ffmpeg.exe`). Stream info is parsed from `ffmpeg -i` output, with the parser
tested on real output text. Revisit if parsing proves brittle.

## D-04 Frame index = position in decode order, never renumbered
Filenames, CSVs and annotations use the original index. Stride and time windows only choose which indices to write.
Stride is applied to the absolute index so different windows select the same frames.

## D-05 Reference coordinates = the stored, decoded pixel grid
No resize, no crop, no rotation. OpenCV auto-rotation is turned off; a rotation tag becomes a `ROTATION_METADATA`
warning. Pixel convention: integer coordinates are pixel centres (OpenCV/numpy indexing). Contact-sheet tiles are
downscaled for display only and say so on the image and in the JSON.

## D-06 Extracted frames are PNG, stride 10 by default
PNG is lossless relative to the decoded pixels (tested bit-exact). JPEG is optional and lossy. A full 30 fps clip is
about 1000 PNGs (several GB), so the default keeps every 10th frame; `--every 1` gives all.

## D-07 Constant frame rate is tested, not assumed
`analyze_timing` classifies intervals against the median with a tolerance of max(5%, 1.5 time-base ticks), so 1 ms
timestamp rounding is not mistaken for variable rate (tested). Gaps, bursts, non-monotonic and duplicate timestamps are
separate issue codes. The analysis only reports; it never resamples or repairs the timeline.

## D-08 Issues have codes and severities
`error` = timeline or pixels not trustworthy, `warning` = likely to hurt tracking/timing, `info` = worth knowing.
Expectation checks (10-30 s, short side >= 720, fps < 50) come from the plan and architecture docs and only flag.

## D-09 Content checks are heuristics on a grayscale analysis copy
Repeated frames (mean abs diff < 0.02) and possible cuts (> 20) use a 160 px grayscale copy that is never saved.
Thresholds are in `configs/video.yaml` and are uncalibrated; they point a human at the contact sheet.

## D-10 Manifest: per-clip JSON, measured vs human fields, conservative usage defaults
One hand-editable JSON per clip (good diffs) with an optional JSONL export. Measured fields are rewritten every
ingest; human fields change only when a value is supplied, so re-ingesting never wipes them. Unknown stays `unknown`
and appears in `review.needs_review`; nothing (URL, licence) is guessed. Defaults follow the plan: research use only,
no redistribution of video or frames. `split` is per clip so train/val are never mixed within one video.

## D-11 Clips containing camera cuts are flagged, not auto-trimmed
Two of the three clips switch to a close-up near the end. Trimming would create new files, which the user did not
ask for. They are recorded in the manifest (`trimmed_no_cuts_or_replays: false`) with the cut frame. Options: label only
frames before the cut, or add a `--end` trim step later. **Needs the user's call.**

## D-12 Annotation format: sparse frames, original pixels, three statuses, explicit negatives
See `docs/ANNOTATION_FORMAT.md`. Statuses `visible/occluded/missing` map to the project's detected/estimated/missing rule.
Absent != missing, so ball precision/recall can use true negatives. Each label carries index and timestamp, cross-checked.

## D-13 Synthetic test videos that encode their frame index
Tests generate videos in which each frame draws its own index as bit blocks, so they prove which frame was extracted
even after lossy encoding, and build a real gap (dropped frames, kept timestamps) with FFmpeg. No real footage in tests.

## D-14 Priority order: people, joints, movement, swings, then racket, then ball (user, 2026-12-24)
Changes the plan doc, which put the ball before the racket. Swing analysis can start from wrist/elbow joints.

## D-15 Court calibration gates the player filter; it must be human-confirmed
Spectators are rejected by court-floor position, not box size. A calibration has status proposed/confirmed and the code refuses
to use an unconfirmed one. One homography per fixed-camera segment; floor points only.

## D-16 No identity method until there are hand labels to score it against
Identity ground truth (A/B per frame around overlaps, plus hit frames) comes first. A = player A, B = player B, arbitrary but fixed per clip.
Label point = mid-hip, in original pixels. `occluded` = annotator's estimate, never an observation.

## D-17 (2026-12-25) Evaluation protocol set by Jeev
- Clip 3 (141504): A = black shirt (Coll), B = blue shirt (ElShorbagy). Ask Jeev before assigning A/B on clips 1 and 2.
- Tune ONLY on clip 2 (141318) after Jeev has labelled it; then run clips 1 and 3 unchanged.
- Method B was run and scored on clip 3 BEFORE any tuning on clip 2 (a peek, nothing changed because of it). Its clip-3 score stays in the comparison, marked "run before tuning on clip 2".
- Comparison page must list overlaps that could not be scored for lack of labels (clip 3: #13 and #15 have no label after) and report inside-overlap accuracy as "not measured" unless enough labels exist, stating how many there were.
- Hits are never given to any method as A/B. Method C may read only a clicked swinging box (+ server per rally) from shot_labels.json.
- Method D runs on Kaggle (free GPU), not Colab; full frame size kept; must work with "Save & Run All".
