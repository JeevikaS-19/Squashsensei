"""Wall lines (out lines, service line, tin) from clicked points. For later ball work; NOT used in tracking.

Purpose: put the wall lines in 3D court coordinates (x across 0..6.4 m, y from the front wall 0..9.75 m, z up, metres)
and project them back onto a frame, so a human can confirm them.

Method
  1. Camera: a 3x4 matrix P is fitted by DLT from (a) floor points taken from the CONFIRMED floor homography and
     (b) the two top corners of the front wall = intersection of the clicked front out line with the clicked left/right
     vertical corner edges.
  2. ONE height is assumed, not measured: the front-wall out line is 4.57 m (official WSF/PSA value). It fixes the vertical scale;
     a single vertical reference is unavoidable with one camera and a floor homography.
  3. Everything else is MEASURED: each clicked point on a wall line is back-projected (camera ray intersected with the wall
     plane) to give its height. The service line and tin heights are the mean of their points, with the spread reported.
     Side-wall out lines are fitted as z = z0 + k*y from their clicked points.
  4. Cross-check printed with every result: the measured service-line height should come out near the regulation 1.78 m if the
     scale assumption and the geometry are consistent. If it does not, the result says so.
  5. Anything not seen in the video (back wall, parts of lines beyond the picture) is drawn dashed and labelled ESTIMATED,
     using regulation values.
Wall planes: front y=0, back y=9.75, left x=0, right x=6.4.
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2, numpy as np

W, L = 6.40, 9.75
REG = {"front_out": 4.57, "service": 1.78, "tin": 0.43, "side_out_front": 4.57, "side_out_back": 2.13, "back_out": 2.13}
LINES = [  # name, plane, what it is, what to click
    ("front_out", "front", "Front wall OUT line (top edge of the front wall)", "points along the line"),
    ("front_service", "front", "Front wall SERVICE line", "points along the line"),
    ("front_tin", "front", "Front wall TIN (top edge of the tin / board)", "points along the top edge of the tin"),
    ("front_left_edge", "vertical", "Vertical corner edge: front wall meets LEFT wall", "points up the edge"),
    ("front_right_edge", "vertical", "Vertical corner edge: front wall meets RIGHT wall", "points up the edge"),
    ("left_out", "left", "LEFT side wall OUT line (sloping line along the top of the left glass wall)", "points along the line"),
    ("right_out", "right", "RIGHT side wall OUT line", "points along the line"),
    ("back_out", "back", "BACK wall OUT line (top edge of the glass back wall: thin horizontal line across the picture, near the spectators)", "points along the line; skip if you cannot see it"),
]

def _norm(pts):
    c = pts.mean(0); s = np.sqrt(2) / np.mean(np.linalg.norm(pts - c, axis=1))
    T = np.eye(len(c) + 1); T[:-1, :-1] *= s; T[:-1, -1] = -s * c; return T
def dlt(X, x):
    X = np.asarray(X, float); x = np.asarray(x, float)
    TX, Tx = _norm(X), _norm(x)
    Xn = (TX @ np.c_[X, np.ones(len(X))].T).T; xn = (Tx @ np.c_[x, np.ones(len(x))].T).T
    A = []
    for Xi, (u, v, _) in zip(Xn, xn):
        A.append(np.r_[Xi, np.zeros(4), -u * Xi]); A.append(np.r_[np.zeros(4), Xi, -v * Xi])
    P = np.linalg.svd(np.array(A))[2][-1].reshape(3, 4)
    P = np.linalg.inv(Tx) @ P @ TX
    return P / np.linalg.norm(P[2, :3])
def project(P, X):
    X = np.atleast_2d(np.asarray(X, float)); h = (P @ np.c_[X, np.ones(len(X))].T).T; return h[:, :2] / h[:, 2:3]
def fit_line(pts):
    """Total-least-squares line through image points -> (point, unit direction, rms residual px)."""
    p = np.asarray(pts, float); c = p.mean(0); d = np.linalg.svd(p - c)[2][0]
    res = np.abs((p - c) @ np.array([-d[1], d[0]])); return c, d, float(np.sqrt((res ** 2).mean()))
def intersect(l1, l2):
    (c1, d1, _), (c2, d2, _) = l1, l2
    t = np.linalg.solve(np.array([d1, -d2]).T, c2 - c1); return c1 + t[0] * d1
def backproject(P, uv, plane):
    """Intersect the camera ray through image point uv with a wall plane. Returns the two free 3D coordinates as a 3D point."""
    axis, val = {"front": (1, 0.0), "back": (1, L), "left": (0, 0.0), "right": (0, W)}[plane]
    free = [i for i in range(3) if i != axis]; u, v = uv; M = np.zeros((2, 2)); b = np.zeros(2)
    for r, (row, q) in enumerate(((P[0], u), (P[1], v))):
        e = row - q * P[2]; M[r] = [e[free[0]], e[free[1]]]; b[r] = -(e[axis] * val + e[3])
    s = np.linalg.solve(M, b); X = np.zeros(3); X[axis] = val; X[free[0]], X[free[1]] = s; return X

def solve(clicks: dict, floor_H: np.ndarray, anchor_out=REG["front_out"]) -> dict:
    """clicks: {line_name: [[x,y],...]} in ORIGINAL pixels. floor_H maps court (m) -> image. Returns the full result dict."""
    fit = {k: fit_line(v) for k, v in clicks.items() if v and len(v) >= 2}
    need = ("front_out", "front_left_edge", "front_right_edge")
    miss = [n for n in need if n not in fit]
    if miss: raise ValueError(f"Need at least 2 clicks on: {miss} to anchor the vertical scale.")
    tl, tr = intersect(fit["front_out"], fit["front_left_edge"]), intersect(fit["front_out"], fit["front_right_edge"])
    gx, gy = np.meshgrid(np.linspace(0, W, 4), np.linspace(0, 5.49, 4)); floor3 = np.c_[gx.ravel(), gy.ravel(), np.zeros(16)]
    fl = floor_H @ np.c_[floor3[:, :2], np.ones(16)].T; floor2 = (fl[:2] / fl[2]).T
    X = np.r_[floor3, [[0, 0, anchor_out], [W, 0, anchor_out]]]; x = np.r_[floor2, [tl], [tr]]
    P = dlt(X, x); rep = np.linalg.norm(project(P, X) - x, axis=1)
    out = {"camera_P": P.tolist(), "anchor": {"assumed": f"front out line = {anchor_out} m (official value; NOT measured)",
           "top_left_px": tl.tolist(), "top_right_px": tr.tolist()},
           "fit_reprojection_px": {"floor_rms": float(np.sqrt((rep[:16] ** 2).mean())), "anchor_max": float(rep[16:].max())}, "lines": {}}
    for name, plane in (("front_service", "front"), ("front_tin", "front"), ("front_out", "front"), ("back_out", "back")):
        if name in clicks and len(clicks[name]) >= 2:
            zs = np.array([backproject(P, p, plane)[2] for p in clicks[name]])
            out["lines"][name] = {"plane": plane, "height_m": float(zs.mean()), "spread_m": float(zs.std()), "n": len(zs),
                                  "regulation_m": REG[{"front_service": "service", "front_tin": "tin", "front_out": "front_out", "back_out": "back_out"}[name]],
                                  "status": "measured" if name != "front_out" else "anchor (assumed)", "line_fit_rms_px": fit[name][2]}
    for name, plane in (("left_out", "left"), ("right_out", "right")):
        if name in clicks and len(clicks[name]) >= 2:
            pts = np.array([backproject(P, p, plane) for p in clicks[name]]); yz = pts[:, [1, 2]]
            k, z0 = np.polyfit(yz[:, 0], yz[:, 1], 1)
            out["lines"][name] = {"plane": plane, "z_at_front_m": float(z0), "z_at_back_m": float(z0 + k * L), "slope_m_per_m": float(k),
                                  "visible_y_range_m": [float(yz[:, 0].min()), float(yz[:, 0].max())], "n": len(yz),
                                  "regulation_front_back_m": [REG["side_out_front"], REG["side_out_back"]],
                                  "status": "measured over the visible range; the rest of the line is extrapolated (ESTIMATED)",
                                  "line_fit_rms_m": float(np.sqrt(((yz[:, 1] - (z0 + k * yz[:, 0])) ** 2).mean()))}
    if "back_out" not in out["lines"]:
        out["lines"]["back_out"] = {"plane": "back", "height_m": REG["back_out"], "status": "ESTIMATED (regulation value; not clicked)", "regulation_m": REG["back_out"]}
    if "front_service" in out["lines"]:
        d = out["lines"]["front_service"]["height_m"] - REG["service"]
        out["cross_check"] = {"service_line_measured_minus_regulation_m": float(d),
                              "consistent": bool(abs(d) < 0.08),
                              "note": "If this is large, the 4.57 m scale assumption or the clicks are off; do not trust the heights."}
    return out

def line_segments(res: dict, tin_h=None, service_h=None) -> dict:
    """3D polylines (list of points) per line plus a 'measured'/'estimated' flag per piece. Heights prefer measured values."""
    ln = res["lines"]; hs = ln.get("front_service", {}).get("height_m", REG["service"]); ht = ln.get("front_tin", {}).get("height_m", REG["tin"])
    segs = {"front_out": ([[0, 0, REG["front_out"]], [W, 0, REG["front_out"]]], "anchor"),
            "front_service": ([[0, 0, hs], [W, 0, hs]], "measured" if "front_service" in ln else "estimated"),
            "front_tin": ([[0, 0, ht], [W, 0, ht]], "measured" if "front_tin" in ln else "estimated"),
            "back_out": ([[0, L, ln["back_out"]["height_m"]], [W, L, ln["back_out"]["height_m"]]], "measured" if ln["back_out"]["status"] == "measured" else "estimated")}
    for name, x in (("left_out", 0.0), ("right_out", W)):
        d = ln.get(name); z0, z1 = (d["z_at_front_m"], d["z_at_back_m"]) if d else (REG["side_out_front"], REG["side_out_back"])
        segs[name] = ([[x, 0, z0], [x, L, z1]], "measured+extrapolated" if d else "estimated")
    return segs

def draw(frame, res, clicks=None):
    P = np.array(res["camera_P"]); out = frame.copy()
    col = {"front_out": (0, 255, 255), "front_service": (0, 200, 0), "front_tin": (255, 160, 0), "left_out": (255, 0, 255), "right_out": (255, 0, 255), "back_out": (0, 120, 255)}
    for name, (pts, kind) in line_segments(res).items():
        a = np.array(pts, float); n = 60; pp = a[0] + (a[1] - a[0]) * np.linspace(0, 1, n)[:, None]
        uv = project(P, pp); dashed = kind in ("estimated",)
        for i in range(n - 1):
            if dashed and (i // 3) % 2: continue
            p1, p2 = tuple(np.int32(uv[i])), tuple(np.int32(uv[i + 1]))
            if max(abs(p1[0]), abs(p1[1]), abs(p2[0]), abs(p2[1])) < 6000: cv2.line(out, p1, p2, col[name], 2, cv2.LINE_AA)
        a0 = tuple(np.int32(uv[n // 2])); a0 = (min(max(a0[0], 10), out.shape[1] - 330), min(max(a0[1], 30), out.shape[0] - 10))
        d = res["lines"].get(name, {}); h = d.get("height_m"); txt = f"{name} {kind}" + (f" {h:.2f}m" if h else "")
        cv2.putText(out, txt, (a0[0], a0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col[name], 2)
    for name, pts in (clicks or {}).items():
        for p in pts: cv2.drawMarker(out, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
    return out

def save(res, path): Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_text(json.dumps(res, indent=2))
