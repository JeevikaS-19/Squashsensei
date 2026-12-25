# Manual annotation format (v1.0)

Design only: no labelling tool exists yet. Code: `src/squash_sensei/annotations/schema.py`
(`new_annotation_file`, `validate_annotations`). One file per clip:
`data/annotations/<clip_id>.annotations.json`.

## Rules that matter

1. **Coordinates are original pixels** of the stored frame (x right, y down, origin top-left, integer = pixel centre,
   floats allowed). Never normalised, resized or rotated. Normalising for the pose graph happens later, from these values.
2. **A label is tied to a frame two ways**: `frame_index` (original decode index) and `timestamp_s`. The validator
   checks both against `outputs/<clip_id>/timestamps.csv`, so a label cannot silently point at the wrong frame.
3. **Statuses** (annotator's view):
   - `visible`: seen and clicked.
   - `occluded`: not visible, annotator's confident estimate. Must never be treated as an observation downstream.
   - `missing`: cannot be determined; `x` and `y` are `null`.
4. **Absent is not missing.** A joint or `ball` that is absent from a listed frame was *not labelled*.
   `"status": "missing"` is an explicit negative ("I looked, it is not there"), needed to score ball precision/recall.
5. **Sparse frames.** Only labelled frames are listed. Split by clip, never inside a clip (`split` lives in the manifest).
6. `player_id` is assigned by the annotator and stable within a clip. It is not a tracker ID.
7. Joint names are the Halpe-26 layout (`HALPE26_JOINTS`, 26 names including heels, big toes, small toes).
   The order and names should be re-checked against rtmlib when pose estimation is added (Phase 2).

## Example

```json
{
  "schema_version": "1.0",
  "clip_id": "recording_2026-12-24_141504",
  "coordinate_system": {"reference": "original_decoded_frame_pixels", "origin": "top-left", "x_axis": "right",
    "y_axis": "down", "pixel_centre_convention": "integer coordinates are pixel centres (OpenCV/numpy indexing)",
    "width": 1732, "height": 1150, "rotation_applied": false, "resized": false},
  "pose_layout": "halpe26",
  "label_source": "manual",
  "annotator": "jv", "created_at": "2026-12-24T15:00:00Z", "tool": null,
  "frames": [
    {"frame_index": 120, "timestamp_s": 4.0,
     "players": [{"player_id": 1, "bbox_xyxy": [700, 420, 820, 760],
        "joints": {"right_wrist": {"x": 812.4, "y": 433.1, "status": "visible"},
                   "right_heel":  {"x": null,  "y": null,  "status": "missing"}}}],
     "ball": {"status": "visible", "x": 640.2, "y": 310.8, "bbox_xyxy": null, "motion_blur": true}}
  ]
}
```

Validate: `python -m squash_sensei validate-annotations data/annotations/<clip_id>.annotations.json`

## Not decided yet

- The labelling tool (CVAT, Label Studio or a small custom viewer) and an importer into this format.
- Racket labels (the plan defers the racket).
- Which 100 frames to label (the plan asks for 100 for the pixel-error measurement); choose across clips and camera views.
