"""Shared inputs and outputs for all four people-tracking methods (A, B, C, D).

Everything a method may read: cached detections, cached poses, the confirmed court calibration, the frame timeline,
the overlap list. Everything it must write: ONE table in a fixed format. Methods never run a detector or pose model
(they read the cache) and never read the answer labels (only comparison/scoring.py does).

Cache files per clip (``outputs/<clip>/cache/``)
  detections.csv : det_id,frame,timestamp_s,x1,y1,x2,y2,confidence       (original pixels; det_id = row number)
  poses.npz      : det_id[N], kpts[N,26,2] (original pixels), kscores[N,26]   (Halpe-26; boxes >= min height only)
  cache_meta.json: model names/versions, thresholds used

Output format (``<method folder>/output/<clip>/people_tracks.csv``), one row per frame per player (A and B always present):
  clip_id,frame,player,det_id,floor_x,floor_y,state,confidence
  state: tracked | uncertain | missing.  det_id empty if no detection.  floor_x/floor_y metres, empty if unknown.
Joint states stay detected / estimated / missing and are never filled in: a joint below its score threshold is 'missing'.
"""
from __future__ import annotations
import csv, json
from dataclasses import dataclass, field
from pathlib import Path
import cv2, numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[3]
OUT_COLUMNS = ["clip_id", "frame", "player", "det_id", "floor_x", "floor_y", "state", "confidence"]
STATES = ("tracked", "uncertain", "missing")

def load_config(path=None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "configs" / "people.yaml").read_text(encoding="utf-8"))

@dataclass
class ClipData:
    clip_id: str; cfg: dict; video: Path; frame_range: tuple[int, int]
    times: np.ndarray                  # timestamp per frame index
    det: pd.DataFrame                  # cached detections (all boxes)
    kpts: dict                         # det_id -> (26,2)
    kscores: dict                      # det_id -> (26,)
    H_court_to_img: np.ndarray
    H_img_to_court: np.ndarray
    court_status: str
    overlaps: pd.DataFrame | None = None
    def has_pose(self, det_id) -> bool: return det_id in self.kpts

def load_clip(clip_id: str, root=None, cfg=None, allow_unconfirmed=False) -> ClipData:
    root = Path(root or ROOT); cfg = cfg or load_config(root / "configs" / "people.yaml"); c = root / "outputs" / clip_id
    cal = json.loads((c / "court" / "court_calibration.json").read_text())
    if cal.get("status") != "confirmed" and not allow_unconfirmed: raise PermissionError(f"{clip_id}: court corners are not confirmed by the user.")
    H = np.array(cal["homography_court_to_image"])
    det = pd.read_csv(c / "cache" / "detections.csv")
    k, s = {}, {}
    if (c / "cache" / "poses.npz").is_file():
        z = np.load(c / "cache" / "poses.npz"); k = dict(zip(z["det_id"].tolist(), z["kpts"])); s = dict(zip(z["det_id"].tolist(), z["kscores"]))
    ov = pd.read_csv(c / "players" / "overlaps_iou.csv") if (c / "players" / "overlaps_iou.csv").is_file() else None
    times = pd.read_csv(c / "timestamps.csv")["timestamp_s"].to_numpy()
    spec = cfg["clips"][clip_id]
    return ClipData(clip_id, cfg, root / spec["video"], tuple(spec["frames"]), times, det, k, s, H, np.linalg.inv(H), cal["status"], ov)

def to_floor(clip: ClipData, x, y) -> tuple[float, float]:
    p = clip.H_img_to_court @ np.array([x, y, 1.0]); return float(p[0] / p[2]), float(p[1] / p[2])

@dataclass
class Candidate:
    det_id: int; frame: int; box: tuple; confidence: float
    floor_x: float; floor_y: float; foot_source: str   # 'foot_joints' or 'box_bottom_centre'
    n_feet: int; on_court: bool

def candidates(clip: ClipData, frame: int) -> list[Candidate]:
    """People who count as players in this frame by the doc's rule (not yet limited to two).
    1. foot points (ankles, heels, toes) with score >= foot_conf are projected to the floor;
    2. keep the person if at least ONE foot point is inside the court + margin (a lunge lifts the other foot);
    3. feet hidden -> use the bottom centre of the box. A foot in the air projects to the wrong floor spot (approximate)."""
    cc, pc = clip.cfg["court"], clip.cfg["pose"]; m = cc["margin_m"]; out = []
    for r in clip.det[clip.det.frame == frame].itertuples():
        did = int(r.det_id); inside = lambda fx, fy: -m <= fx <= cc["width_m"] + m and -m <= fy <= cc["length_m"] + m
        pts = []
        if clip.has_pose(did):
            kp, sc = clip.kpts[did], clip.kscores[did]
            pts = [to_floor(clip, *kp[j]) for j in pc["foot_joints"] if sc[j] >= pc["foot_conf"]]
        if pts:
            keep = any(inside(*p) for p in pts); ins = [p for p in pts if inside(p[0], p[1])] or pts
            fx, fy = float(np.mean([p[0] for p in ins])), float(np.mean([p[1] for p in ins])); src, n = "foot_joints", len(pts)
        else:
            fx, fy = to_floor(clip, (r.x1 + r.x2) / 2, r.y2); keep = inside(fx, fy); src, n = "box_bottom_centre", 0
        if keep and (r.y2 - r.y1) >= pc["min_box_height_px_for_pose"] * 0.5:   # drop absurdly small boxes that slip through
            out.append(Candidate(did, frame, (r.x1, r.y1, r.x2, r.y2), float(r.confidence), fx, fy, src, n, True))
    return out

def limit_to_two(cands: list[Candidate], prev: list[Candidate] | None, log: list | None = None, max_players=2) -> list[Candidate]:
    """Rule 4: if more than two qualify keep the two that best continue the previous positions and box sizes; log the frame."""
    if len(cands) <= max_players: return cands
    if log is not None: log.append({"frame": cands[0].frame, "n_candidates": len(cands)})
    if not prev:   # no history: take the largest boxes (players are far bigger than anything else on the floor)
        return sorted(cands, key=lambda c: -(c.box[3] - c.box[1]))[:max_players]
    def cost(c, p): return np.hypot(c.floor_x - p.floor_x, c.floor_y - p.floor_y) + 0.002 * abs((c.box[3] - c.box[1]) - (p.box[3] - p.box[1]))
    best, bc = None, 1e18
    import itertools
    for combo in itertools.combinations(cands, max_players):
        for perm in itertools.permutations(prev[:max_players]):
            t = sum(cost(a, b) for a, b in zip(combo, perm))
            if t < bc: bc, best = t, combo
    return list(best)

def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return i / u if u > 0 else 0.0

def player_frames(clip: ClipData, log=None) -> dict[int, list[Candidate]]:
    """frame -> up to two player candidates, for every frame in the clip's valid range. Shared by all methods."""
    out, prev = {}, None
    for f in range(clip.frame_range[0], clip.frame_range[1] + 1):
        c = limit_to_two(candidates(clip, f), prev, log, clip.cfg["players"]["max_players"]); out[f] = c
        if c: prev = c
    return out

def find_overlaps(clip: ClipData, pf: dict, iou_thr=None, merge_gap=None) -> list[dict]:
    """Doc definition: overlap = the two player boxes share IoU > iou_thr, or only one of the two is detected. Runs closer than merge_gap merged."""
    iou_thr = iou_thr if iou_thr is not None else clip.cfg["overlap"]["iou"]; merge_gap = merge_gap if merge_gap is not None else clip.cfg["overlap"]["merge_gap_frames"]
    bad = [f for f, c in pf.items() if len(c) < 2 or iou(c[0].box, c[1].box) > iou_thr]
    runs = []
    for f in bad:
        if runs and f - runs[-1][1] <= merge_gap: runs[-1][1] = f   # gap < merge_gap frames between runs -> merge
        else: runs.append([f, f])
    return [{"segment_id": i + 1, "start_frame": a, "end_frame": b, "n_frames": b - a + 1,
             "start_s": float(clip.times[a]), "end_s": float(clip.times[b]), "duration_s": float(clip.times[b] - clip.times[a] + np.median(np.diff(clip.times)))}
            for i, (a, b) in enumerate(runs)]

def write_tracks(rows: list[dict], path):
    """rows: dicts with OUT_COLUMNS keys. Validates the format so every method writes the same thing."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); seen = set()
    for r in rows:
        assert r["player"] in ("A", "B") and r["state"] in STATES, r
        k = (r["frame"], r["player"]); assert k not in seen, f"duplicate row {k}"; seen.add(k)
        if r["state"] == "missing": assert r.get("det_id") in (None, "") , "a missing player must have no det_id"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, OUT_COLUMNS); w.writeheader()
        for r in sorted(rows, key=lambda r: (r["frame"], r["player"])):
            w.writerow({k: ("" if r.get(k) is None else (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k])) for k in OUT_COLUMNS})

def read_tracks(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"det_id": "Int64"})
