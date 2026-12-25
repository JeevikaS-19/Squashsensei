"""Click tool for wall lines on one reference frame (OpenCV window). Output: data/annotations/<clip>.wall_clicks.json.

For each line in turn (see calibration.walls.LINES) click several points ALONG the visible line, spread out as far as you
can. Skip a line that is not visible. Zoom (z) before clicking thin lines. Nothing is assumed about a line's height here;
heights are computed afterwards from where you clicked (calibration/walls.py).
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2, numpy as np
from .click_window import DisplayMap, open_window, place_window, window_fits
from ..calibration import walls as Wl
from ..ingestion.video_loader import VideoSource

COL = [(0, 255, 255), (0, 220, 0), (255, 160, 0), (255, 255, 0), (255, 255, 0), (255, 0, 255), (255, 0, 255)]
HELP = ["LEFT click = add a point on the current line     u = undo last point     x = clear this line",
        "n / Enter = next line     b = previous line     s = line not visible, skip     z = zoom 4x at cursor     0 = full view",
        "r = show / hide the computed wall lines     q = save and quit"]

def new_file(clip_id, frame_index, W, H):
    return {"schema_version": "1.0", "clip_id": clip_id, "frame_index": frame_index,
            "coordinate_system": {"reference": "original_decoded_frame_pixels", "origin": "top-left", "width": W, "height": H},
            "lines": {n: {"points": [], "skipped": False} for n, *_ in Wl.LINES}}

def clicks_of(data): return {k: v["points"] for k, v in data["lines"].items() if v["points"]}

def make_mouse_handler(st, data, path):
    def on_mouse(ev, x, y, flags, _):
        ox, oy = st["dm"].to_original(x, y); st["hover"] = (ox, oy)
        if ev == cv2.EVENT_LBUTTONDOWN:
            name = Wl.LINES[st["line"]][0]; data["lines"][name]["points"].append([round(ox, 2), round(oy, 2)]); data["lines"][name]["skipped"] = False
            save(data, path)
    return on_mouse

def save(data, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(path)

def render(frame, st, data, result=None, err=None):
    dm = st["dm"]; img = dm.resize(frame).copy()
    for i, (name, *_r) in enumerate(Wl.LINES):
        pts = data["lines"][name]["points"]
        for p in pts:
            d = dm.to_display(*p)
            if 0 <= d[0] < dm.disp_w and 0 <= d[1] < dm.disp_h: cv2.drawMarker(img, (int(round(d[0])), int(round(d[1]))), COL[i], cv2.MARKER_CROSS, 16, 1)
        if len(pts) >= 2:
            c, dd, _ = Wl.fit_line(pts); a = [dm.to_display(*(c - dd * 4000)), dm.to_display(*(c + dd * 4000))]
            cv2.line(img, tuple(int(v) for v in a[0]), tuple(int(v) for v in a[1]), COL[i], 1, cv2.LINE_AA)
    if st["show"] and result:
        full = Wl.draw(frame, result); img = dm.resize(full)
    name, plane, desc, how = Wl.LINES[st["line"]]; n = len(data["lines"][name]["points"])
    head = [f"[{st['line']+1}/{len(Wl.LINES)}] {desc}", f"{n} point(s) clicked - {how}" + ("   (SKIPPED)" if data["lines"][name]["skipped"] else "") + (f"   zoom {st['dm'].src_w/st['dm']._cw:.0f}x" if dm.cw else ""),
            err or HELP[0]]
    if st["hover"] is not None:
        hx, hy = (int(round(v)) for v in dm.to_display(*st["hover"])); cv2.line(img, (hx - 10, hy), (hx + 10, hy), (0, 255, 0), 1); cv2.line(img, (hx, hy - 10), (hx, hy + 10), (0, 255, 0), 1)
        head[2] = (err or HELP[0]) if False else head[2]
    cv2.rectangle(img, (0, 0), (img.shape[1], 92), (0, 0, 0), -1)
    for j, t in enumerate(head): cv2.putText(img, t, (10, 26 + 28 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255) if j < 2 else (200, 200, 200), 2 if j < 2 else 1)
    cv2.putText(img, HELP[1], (10, img.shape[0] - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1); cv2.putText(img, HELP[2], (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img

def compute(data, court_json):
    cal = json.loads(Path(court_json).read_text())
    if cal.get("status") != "confirmed": raise PermissionError("The floor calibration is not confirmed.")
    return Wl.solve(clicks_of(data), np.array(cal["homography_court_to_image"]))

def run(video, clip_id, frame_index, clicks_path, court_json, out_dir):
    with VideoSource(video) as s:
        frame = next(f for i, f in s.iter_frames(frame_index, frame_index + 1)); H, W = frame.shape[:2]
    data = json.loads(Path(clicks_path).read_text()) if Path(clicks_path).is_file() else new_file(clip_id, frame_index, W, H)
    name = f"wall lines - {clip_id} - frame {frame_index}"; full = open_window(name, W, H)
    st = {"dm": full, "full": full, "line": 0, "hover": None, "show": False}; result = None; err = None
    cv2.setMouseCallback(name, make_mouse_handler(st, data, clicks_path)); placed = False
    while True:
        cv2.imshow(name, render(frame, st, data, result, err))
        if not placed:
            place_window(name); placed = True
            if not window_fits(name): print("WARNING: the window does not fit on your screen")
        k = cv2.waitKeyEx(30)
        if k == -1: continue
        ch = chr(k) if 0 <= k < 128 else ""; ln = Wl.LINES[st["line"]][0]
        if ch in ("n", "\r"): st["line"] = min(st["line"] + 1, len(Wl.LINES) - 1)
        elif ch == "b": st["line"] = max(st["line"] - 1, 0)
        elif ch == "s": data["lines"][ln]["skipped"] = True; data["lines"][ln]["points"] = []; save(data, clicks_path); st["line"] = min(st["line"] + 1, len(Wl.LINES) - 1)
        elif ch == "u" and data["lines"][ln]["points"]: data["lines"][ln]["points"].pop(); save(data, clicks_path)
        elif ch == "x": data["lines"][ln]["points"] = []; save(data, clicks_path)
        elif ch == "z" and st["hover"]: st["dm"] = st["full"].zoomed(*st["hover"], 4)
        elif ch == "0": st["dm"] = st["full"]
        elif ch == "r":
            st["show"] = not st["show"]; err = None
            if st["show"]:
                try: result = compute(data, court_json)
                except Exception as e: st["show"] = False; err = f"cannot compute yet: {e}"
        elif ch == "q": break
    save(data, clicks_path); cv2.destroyAllWindows()
    try:
        res = compute(data, court_json); Wl.save(res, Path(out_dir) / "court_walls.json")
        cv2.imwrite(str(Path(out_dir) / "court_walls_overlay.png"), Wl.draw(frame, res, clicks_of(data))); return res
    except Exception as e:
        print("Walls not computed:", e); return None
