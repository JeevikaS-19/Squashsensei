"""Annotation format for future MANUAL pose and ball labels (design + validator; no labelling tool yet).

Purpose
    Fix, before any labelling starts, exactly how a hand label is stored, so
    labels made now stay usable by every later stage (pose evaluation, ball
    detector training, pixel-error measurement).

Input
    A JSON file per clip: ``data/annotations/<clip_id>.annotations.json``.

Output
    Validation errors (empty list = valid). Nothing here trains or evaluates.

File layout (schema_version "1.0")
    {
      "schema_version": "1.0",
      "clip_id": "...",                       # must exist in the clip manifest
      "coordinate_system": {                  # copied from the manifest, checked on load
        "reference": "original_decoded_frame_pixels",
        "origin": "top-left", "x_axis": "right", "y_axis": "down",
        "pixel_centre_convention": "integer coordinates are pixel centres (OpenCV/numpy indexing)",
        "width": W, "height": H, "rotation_applied": false, "resized": false
      },
      "pose_layout": "halpe26",
      "label_source": "manual" | "model_prelabel_corrected",
      "annotator": "initials or id", "created_at": "...", "tool": "...",
      "frames": [
        {
          "frame_index": 120,                 # ORIGINAL decoded index (see timestamps.csv)
          "pts": 120000,                      # optional integer, must match timestamps.csv if present
          "timestamp_s": 4.0,                 # must match timestamps.csv within tolerance
          "players": [
            {"player_id": 1,                  # annotator-assigned, stable within the clip
             "bbox_xyxy": [x1, y1, x2, y2] | null,
             "joints": {"right_wrist": {"x": 812.4, "y": 433.1, "status": "visible"},
                        "right_heel":  {"x": null, "y": null, "status": "missing"}}}
          ],
          "ball": {"status": "visible", "x": 640.2, "y": 310.8,
                   "bbox_xyxy": [x1, y1, x2, y2] | null, "motion_blur": true | false | null}
        }
      ]
    }

Design choices
    * Coordinates are ORIGINAL pixels of the stored frame, floats allowed.
      Never normalised, resized or rotated in the file. Normalisation (centre on
      mid-hip, divide by torso length) happens only when building the pose graph.
    * Status mirrors the project's detected/estimated/missing rule, from the
      annotator's point of view:
        visible  - the annotator can see the point and clicked it
        occluded - not visible but the annotator is confident where it is
                   (an annotator ESTIMATE; must never be used as if observed)
        missing  - position cannot be determined; x and y are null
    * Absent vs missing. A joint (or ``ball``) that is ABSENT from a labelled
      frame was not labelled. ``"status": "missing"`` is an explicit negative
      label ("looked, not there"), needed for ball precision/recall.
    * Frames are sparse: only labelled frames are listed. The unit that must
      never be split across train/val is the CLIP (see manifest ``split``).
    * ``frame_index`` + ``timestamp_s`` are both stored and cross-checked
      against ``timestamps.csv`` so a label can never drift to the wrong frame.
"""

from __future__ import annotations

import math

SCHEMA_VERSION = "1.0"
POSE_LAYOUTS = {"halpe26"}
LABEL_SOURCES = ("manual", "model_prelabel_corrected")
STATUSES = ("visible", "occluded", "missing")

# Halpe-26 joint order (RTMPose Halpe26 / rtmlib). Verify against rtmlib when pose is added in Phase 2.
HALPE26_JOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
)
LAYOUT_JOINTS = {"halpe26": HALPE26_JOINTS}


def new_annotation_file(clip_id: str, width: int, height: int, annotator: str, created_at: str,
                        label_source: str = "manual", tool: str | None = None) -> dict:
    """Empty, valid annotation document for a clip."""
    return {
        "schema_version": SCHEMA_VERSION,
        "clip_id": clip_id,
        "coordinate_system": {
            "reference": "original_decoded_frame_pixels",
            "origin": "top-left", "x_axis": "right", "y_axis": "down",
            "pixel_centre_convention": "integer coordinates are pixel centres (OpenCV/numpy indexing)",
            "width": width, "height": height, "rotation_applied": False, "resized": False,
        },
        "pose_layout": "halpe26",
        "label_source": label_source,
        "annotator": annotator, "created_at": created_at, "tool": tool,
        "frames": [],
    }


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_point(p: dict, where: str, w: int, h: int, errs: list[str]) -> None:
    status = p.get("status")
    if status not in STATUSES:
        errs.append(f"{where}: status {status!r} not in {STATUSES}")
        return
    x, y = p.get("x"), p.get("y")
    if status == "missing":
        if x is not None or y is not None:
            errs.append(f"{where}: status 'missing' requires x and y to be null")
        return
    if not (_is_num(x) and _is_num(y)):
        errs.append(f"{where}: status {status!r} requires numeric x and y")
        return
    # allow a small margin: joints of a partly out-of-frame player can lie just outside
    if not (-w * 0.1 <= x <= w * 1.1 and -h * 0.1 <= y <= h * 1.1):
        errs.append(f"{where}: ({x}, {y}) is far outside the {w}x{h} frame - wrong resolution or normalised coordinates?")


def _check_bbox(b, where: str, errs: list[str]) -> None:
    if b is None:
        return
    if not (isinstance(b, list) and len(b) == 4 and all(_is_num(v) for v in b)):
        errs.append(f"{where}: bbox_xyxy must be [x1, y1, x2, y2] numbers or null")
    elif b[2] <= b[0] or b[3] <= b[1]:
        errs.append(f"{where}: bbox_xyxy has non-positive width or height")


def validate_annotations(
    data: dict,
    frame_times_s: list[float] | None = None,
    manifest_entry: dict | None = None,
    time_tolerance_s: float = 1e-3,
) -> list[str]:
    """Validate structure; optionally cross-check frames against the clip's timeline and manifest."""
    errs: list[str] = []
    for k in ("schema_version", "clip_id", "coordinate_system", "pose_layout", "label_source", "frames"):
        if k not in data:
            errs.append(f"missing top-level key {k!r}")
    if errs:
        return errs
    if data["schema_version"] != SCHEMA_VERSION:
        errs.append(f"unsupported schema_version {data['schema_version']!r}")
    if data["pose_layout"] not in POSE_LAYOUTS:
        errs.append(f"unknown pose_layout {data['pose_layout']!r}")
    if data["label_source"] not in LABEL_SOURCES:
        errs.append(f"label_source must be one of {LABEL_SOURCES}")

    cs = data["coordinate_system"]
    if cs.get("reference") != "original_decoded_frame_pixels" or cs.get("origin") != "top-left":
        errs.append("coordinate_system must be original_decoded_frame_pixels with top-left origin")
    if cs.get("rotation_applied") or cs.get("resized"):
        errs.append("coordinate_system.rotation_applied/resized must be false: labels use original pixels")
    w, h = cs.get("width"), cs.get("height")
    if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
        errs.append("coordinate_system.width/height must be positive integers")
        return errs
    if manifest_entry:
        if manifest_entry["clip_id"] != data["clip_id"]:
            errs.append("clip_id differs from manifest entry")
        if (manifest_entry["video"]["width"], manifest_entry["video"]["height"]) != (w, h):
            errs.append(f"coordinate_system {w}x{h} differs from manifest video "
                        f"{manifest_entry['video']['width']}x{manifest_entry['video']['height']}")

    joints_allowed = set(LAYOUT_JOINTS.get(data["pose_layout"], ()))
    seen_frames: set[int] = set()
    for fi, fr in enumerate(data["frames"]):
        where = f"frames[{fi}]"
        idx = fr.get("frame_index")
        if not (isinstance(idx, int) and idx >= 0):
            errs.append(f"{where}: frame_index must be a non-negative integer")
            continue
        if idx in seen_frames:
            errs.append(f"{where}: duplicate frame_index {idx}")
        seen_frames.add(idx)
        if not _is_num(fr.get("timestamp_s")):
            errs.append(f"{where}: timestamp_s required (cross-check against timestamps.csv)")
        if frame_times_s is not None:
            if idx >= len(frame_times_s):
                errs.append(f"{where}: frame_index {idx} beyond the clip's {len(frame_times_s)} frames")
            elif _is_num(fr.get("timestamp_s")) and abs(frame_times_s[idx] - fr["timestamp_s"]) > time_tolerance_s:
                errs.append(f"{where}: timestamp_s {fr['timestamp_s']} does not match timeline "
                            f"{frame_times_s[idx]:.6f} for frame {idx}")
        pids = set()
        for pi, pl in enumerate(fr.get("players", [])):
            pw = f"{where}.players[{pi}]"
            pid = pl.get("player_id")
            if not (isinstance(pid, int) and pid > 0):
                errs.append(f"{pw}: player_id must be a positive integer")
            elif pid in pids:
                errs.append(f"{pw}: duplicate player_id {pid} in frame")
            pids.add(pid)
            _check_bbox(pl.get("bbox_xyxy"), pw, errs)
            for name, pt in (pl.get("joints") or {}).items():
                if name not in joints_allowed:
                    errs.append(f"{pw}: unknown joint {name!r} for layout {data['pose_layout']}")
                else:
                    _check_point(pt, f"{pw}.joints.{name}", w, h, errs)
        if "ball" in fr:
            _check_point(fr["ball"], f"{where}.ball", w, h, errs)
            _check_bbox(fr["ball"].get("bbox_xyxy"), f"{where}.ball", errs)
    return errs
