# Dataset card: Squash Sensei v1 clips

Status: draft, 3 clips. Last updated 2026-12-24.

## Purpose
Prepare squash footage for tracking research: check what a clip supports (camera angle, player and ball visibility,
timing) before running detectors. Not yet a training or evaluation set.

## Contents (`v1_clips/`, manifest in `data/manifest/clips/`)

| clip_id | Resolution | Frames | Duration | fps | Notes |
| --- | --- | --- | --- | --- | --- |
| recording_2026-12-24_140400 | 1428x1172 | 1045 | 34.83 s | 30, constant | Cut to close-up at frame 848 |
| recording_2026-12-24_141318 | 1766x1198 | 885 | 29.50 s | 30, constant | Cut to close-up at frame 793 |
| recording_2026-12-24_141504 | 1732x1150 | 885 | 29.50 s | 30, constant | No cut found |

All three: H.264, yuv420p, square pixels, no rotation tag, AAC audio present, a Windows taskbar visible in the final frames.
From the contact sheets (human-checked by Claude, please confirm): PSA tour match footage, two players, wide high-back view,
fixed camera for the wide portions, blue court walls. Ball size and visibility have NOT been measured.

## Provenance and usage
- **Source URLs: not recorded.** The files are named `Recording <date> <time>.mp4` and look like screen recordings of
  online video (`source.acquisition_method = screen_recording`). Fill `source.url`, `title`, `channel`, `original_time_range`.
- **Permission: unknown** for all clips. Defaults in the manifest: research use only, no redistribution of video or frames
  (plan: "Use the clips for your own research and don't republish the frames without permission").
- Broadcast footage of identifiable people: keep raw clips and frames out of Git and out of public repositories.

## Quality caveats (measured)
- 30 fps only; the ball will move far between frames.
- 6.6-7.4% of frames repeat the previous frame (cause not established: broadcast, recorder, or both).
- Screen recording: not the original encode, so compression artefacts and the recorder's frame timing are baked in.
- Resolution differs per clip (likely the recorded window size), so pixel scale differs between clips.
- Clips with cuts violate the plan's "no cuts or replays" rule unless trimmed or restricted to pre-cut frames.

## Splits
`split` is `unassigned`. When assigned, it is per clip; frames from one clip never go to different splits.
Three clips from the same match and camera are not independent, so any metric from them is optimistic.

## Annotations
None yet. Format defined in `docs/ANNOTATION_FORMAT.md` (Halpe-26 pose, ball, original pixel coordinates).

## Coordinate system
Original stored frame pixels, origin top-left, unscaled and unrotated. Manifest field `video.coordinate_reference`.
