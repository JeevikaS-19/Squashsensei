# Project status

Last updated: 2026-12-24

## Phase 1: video ingestion, inspection and dataset preparation (roadmap phases 0-1, minus court calibration)

**Milestone state: implemented and tested; waiting for the user's review.**

### Done

- [x] Python package, config, CLI, `.gitignore`, README (`pip install -e .`)
- [x] Video loading (OpenCV, sequential, original pixels, no auto-rotation)
- [x] Exact per-frame timestamps from FFmpeg PTS; constant-frame-rate tested, never assumed
- [x] Frame extraction by original index with timestamps (`frames_index.csv`, `timestamps.csv`)
- [x] Metadata report (JSON and Markdown) with severity-graded issues
- [x] Contact sheets with tile-to-frame map
- [x] Clip manifest schema, validator, merge that preserves hand-entered fields
- [x] Annotation format design and validator (`docs/ANNOTATION_FORMAT.md`)
- [x] 36 tests passing (loader, timestamps, extraction, report, contact sheet, manifest, annotations)
- [x] Run on the 3 clips in `v1_clips/` (every 30th frame extracted); manifest entries written and valid

### Measured on the three clips (facts, not evaluation)

| Clip | Resolution | Frames | Duration | Rate | Cut found | Repeated frames |
| --- | --- | --- | --- | --- | --- | --- |
| recording_2026-12-24_140400 | 1428x1172 | 1045 | 34.83 s | 30.000 fps, constant | frame 848 | 6.9% |
| recording_2026-12-24_141318 | 1766x1198 | 885 | 29.50 s | 30.000 fps, constant | frame 793 | 7.4% |
| recording_2026-12-24_141504 | 1732x1150 | 885 | 29.50 s | 30.000 fps, constant | none | 6.6% |

Observed on the contact sheets: all three are PSA broadcast footage, wide high-back view, two players, with a Windows
taskbar visible in the final frames (so they are screen recordings, not original downloads). Two clips cut to a
close-up camera near the end, which breaks the "no camera cuts" rule in the plan. Use frames before the cut only, or trim.

### Not done / open

- [ ] **User to fill in:** `source.url` and `usage.permission_status` for each clip (unknown, never guessed)
- [ ] Decide whether to trim the two clips with cuts (see DECISIONS D-11)
- [ ] Court calibration (roadmap Phase 1 lists manual homography; it was not in this milestone's task list)
- [ ] Labelling tool and the first 100 hand-labelled frames
- [ ] Phases 2+ (players, pose, ball) have not been started, by instruction

### Known limitations

- Repeated-frame and cut detectors are heuristics with uncalibrated thresholds (`configs/video.yaml`). The 6-7% repeated
  frames could come from the broadcast, the recorder or both; the cause is not established.
- Only the timeline of the file as recorded is known. These recordings are two generations from the broadcast, so they
  say nothing about the original camera frame rate.
- FFmpeg `ffprobe` is not installed here; stream info is parsed from `ffmpeg -i` text. Parsing is unit-tested against real output.
- Contact-sheet tiles at 320 px are too small to judge the ball; use full-resolution frames or `--sheet-tile-width`.
- Halpe-26 joint order was written from memory of the standard layout; verify against rtmlib in Phase 2.

## Phase 2 (players, pose): started 2026-12-24

Code: `tracking/player_tracker.py` (YOLO11m + ByteTrack, writes `player_tracks.csv` in original pixels with frame index
and timeline timestamp), `visualization/tracking_overlay.py`. Installed: ultralytics 8.4.254, rtmlib 0.0.16, lap.
CPU only: about 0.7 s per frame at imgsz 1280, so a 300-frame window takes about 4 minutes.

### First measurement: clip 3 (recording_2026-12-24_141504), frames 0-299 (10 s), default ByteTrack
- 18 raw track IDs in 300 frames. About 13 are spectators behind the glass: boxes around 50-65 px high with the foot line
  at y~617. Players are boxes over 300 px high, confidence about 0.9. A height > 200 px filter separates them in this clip only;
  it is a heuristic tied to this camera, not a general rule (court calibration is the proper fix).
- After the filter: 2 players should be present in every frame. They were in 272 of 300 frames. The other 28 are the
  frames where the players overlap or one box is lost.
- Identity: the black-shirt player kept one ID from frame 43 (id16 after id2 for frames 0-39). The blue-shirt player
  got three IDs (id1, id25, id31), i.e. two identity changes, during the overlap at frames 39-144.
- In the 9 frames I inspected by eye (frames 0, 39, 43, 78, 82, 140, 144, 200, 299), I saw no swap of one player's ID onto
  the other. Only those 9 frames were checked, not all 300.
- This is one 10 s window of one clip and one visual check, not a tracking benchmark. No ground truth exists yet.
- Pose has NOT been run yet.

### People tracking: groundwork before any identity method (2026-12-24)
Scope set by the user: people only, no ball or racket, and NO identity method yet.
- **Court calibration (proposed, not confirmed):** `calibration/court.py`, `outputs/<clip3>/court/court_calibration.json`
  and `court_overlay_proposed.png`. Four floor points read off frame 0: front-left (428,678), front-right (1320,678),
  short-line left (282,868), short-line right (1468,870). Independent check: the homography predicts the service-box back line
  ends at (220,949) and (1532,952) against measured (217,950) and (1533,952), and the T within 4 px of the half-court line.
  `status` is "proposed" and the loader refuses to use a non-confirmed calibration. The back wall base is cut off by the
  recording, so the floor polygon ends at the picture edge. Valid only for clip 3 (no camera cut).
- **Person detections, all 885 frames of clip 3:** `players/person_detections.csv` (YOLO11m, no tracking, no IDs).
- **Overlap list (clip 3):** 17 segments, 309 of 885 frames (35%) in overlap or with a player box lost; shortest 2 frames,
  longest 42 frames (1.4 s). Definition: fewer than 2 player-sized boxes, or the top-2 boxes overlap with
  intersection / smaller-box-area >= 0.10; gaps up to 5 frames bridged. `players/overlaps.csv`. Thresholds are first guesses.
  Player filter used: box height >= 200 px. Cross-check against the proposed floor: 1721 tall boxes have feet on the floor,
  6 do not; 29 short boxes have feet on the floor. 9 frames show 3 tall boxes (cause not checked), which could affect the list.
- **Hand-labelling tool:** `python -m squash_sensei label-identity` (A/B mid-hip clicks, hit frames; autosaves to
  `data/annotations/<clip>.identity_labels.json`). Format in `labeling/identity_labels.py`. Tested at the data layer and rendering;
  the interactive window itself has not been driven by a human yet.
