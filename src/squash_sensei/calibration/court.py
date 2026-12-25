"""Court calibration: image <-> court-floor mapping from clicked landmarks.

Purpose: know where the court floor is in the image, so non-court people (spectators) can be rejected
and, later, feet can be placed on a top-down court in metres.
Input: image points of known court landmarks (original pixel coordinates) for ONE fixed-camera segment.
Output: ``court_calibration.json`` (points, homography, floor polygon, status) and an overlay PNG.
Design choices
  * Landmarks use the standard WSF court: width 6.40 m, front wall to short line 5.49 m,
    front wall to back edge of the service boxes 7.09 m. Court coordinates: x across (0 = left wall),
    y from the front wall toward the back, metres.
  * A homography is valid ONLY for points on the floor (the plan's own warning). It cannot place the
    ball in the air or a raised wrist.
  * ``status`` is "proposed" until a human confirms it; consumers must refuse a "proposed" calibration.
  * Valid only for frames before any camera cut (``valid_frames``).
  * The recording crops the bottom of the court, so the floor polygon stops at the visible frame edge.
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2, numpy as np

COURT_W, SHORT_LINE, SERVICE_BACK = 6.40, 5.49, 7.09

LANDMARKS = {  # name -> (x_m, y_m)
    "front_left_floor": (0.0, 0.0), "front_right_floor": (COURT_W, 0.0),
    "short_line_left": (0.0, SHORT_LINE), "short_line_right": (COURT_W, SHORT_LINE),
}

def homography(image_pts: dict) -> np.ndarray:
    names = list(LANDMARKS)
    src = np.float32([LANDMARKS[n] for n in names]); dst = np.float32([image_pts[n] for n in names])
    return cv2.getPerspectiveTransform(src, dst)   # court(m) -> image(px)

def to_image(H, x, y):
    p = H @ np.array([x, y, 1.0]); return p[:2] / p[2]

def floor_polygon(H, bottom_y_px: float) -> list[list[float]]:
    """Front wall base + both side-wall bases, cut off where the picture ends."""
    d = next(d for d in np.arange(2, 20, 0.01) if to_image(H, 0, d)[1] >= bottom_y_px)
    return [to_image(H, 0, 0).tolist(), to_image(H, COURT_W, 0).tolist(),
            to_image(H, COURT_W, d).tolist(), to_image(H, 0, d).tolist()]

def build(image_pts: dict, bottom_y_px: float, valid_frames: list[int], status: str = "proposed", notes: str = "") -> dict:
    H = homography(image_pts)
    return {"schema_version": "1.0", "status": status, "notes": notes,
            "coordinate_reference": "original decoded frame pixels, origin top-left",
            "image_points": {k: list(map(float, v)) for k, v in image_pts.items()},
            "court_points_m": {k: list(v) for k, v in LANDMARKS.items()},
            "court_dimensions_m": {"width": COURT_W, "front_to_short_line": SHORT_LINE, "front_to_service_box_back": SERVICE_BACK},
            "homography_court_to_image": H.tolist(),
            "floor_polygon_px": floor_polygon(H, bottom_y_px), "valid_frames": valid_frames,
            "floor_only": True}

def draw_overlay(frame, cal: dict):
    H = np.array(cal["homography_court_to_image"]); out = frame.copy()
    poly = np.int32(cal["floor_polygon_px"])
    layer = out.copy(); cv2.fillPoly(layer, [poly], (0, 255, 0)); out = cv2.addWeighted(layer, 0.18, out, 0.82, 0)
    cv2.polylines(out, [poly], True, (0, 255, 0), 3)
    for y, col in ((SHORT_LINE, (0, 200, 255)), (SERVICE_BACK, (255, 200, 0))):      # predicted lines
        a, b = to_image(H, 0, y), to_image(H, COURT_W, y); cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), col, 1)
    a, b = to_image(H, COURT_W/2, SHORT_LINE), to_image(H, COURT_W/2, 9.4); cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (255, 0, 255), 1)
    for n, (x, y) in cal["image_points"].items():
        cv2.circle(out, (int(x), int(y)), 9, (0, 0, 255), 2); cv2.drawMarker(out, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(out, f"{n} ({x:.0f},{y:.0f})", (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(out, f"calibration status: {cal['status'].upper()}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return out

def save(cal: dict, path): Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_text(json.dumps(cal, indent=2))
def load(path) -> dict: return json.loads(Path(path).read_text())

def require_confirmed(cal: dict) -> dict:
    if cal.get("status") != "confirmed":
        raise PermissionError("Court calibration is not confirmed by a human; refusing to use it.")
    return cal
