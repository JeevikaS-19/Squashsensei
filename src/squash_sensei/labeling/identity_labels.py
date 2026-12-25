"""Hand labels for player identity (A / B) and hit frames. Data layer only (no GUI), so it is testable.

Purpose: ground truth for "who is who" around overlaps, and the frame of each hit, so that any future
identity method can be scored against a human, not against itself.
Input/Output: ``data/annotations/<clip_id>.identity_labels.json`` (schema below).
Schema 1.0
  players  : {"A": {"description": "..."}, "B": {...}}   A and B are arbitrary, fixed for the whole clip.
  frames   : [{"frame_index", "timestamp_s", "A": point|null, "B": point|null}]  (sparse; only labelled frames)
  point    : {"x","y","status"}  x,y in ORIGINAL frame pixels = the player's mid-hip (centre of the hips).
             status visible  = you can see the hips and clicked them
                    occluded = hidden (e.g. behind the other player) but you are confident where they are
                    missing  = you looked and the player is not in the frame (x,y null)
             A key absent from a frame means "not labelled", which is different from "missing".
  hits     : [{"frame_index","timestamp_s","player": "A"|"B"|"unknown","note"}]
             hit = the frame where a racket first contacts the ball (wall/floor bounces are NOT hits).
Design: labels carry both frame_index and timestamp (cross-checked against timestamps.csv on validation),
coordinates are original pixels, and every save is atomic so a crash cannot corrupt the file.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path

SCHEMA_VERSION = "1.0"
WHO = ("A", "B")
STATUSES = ("visible", "occluded", "missing")
HIT_PLAYERS = ("A", "B", "unknown")

def new_file(clip_id, width, height, a_desc, b_desc):
    return {"schema_version": SCHEMA_VERSION, "clip_id": clip_id,
            "coordinate_system": {"reference": "original_decoded_frame_pixels", "origin": "top-left",
                                  "width": width, "height": height, "point_meaning": "mid-hip"},
            "players": {"A": {"description": a_desc}, "B": {"description": b_desc}}, "frames": [], "hits": []}

def _frame(data, idx, t, create=True):
    for f in data["frames"]:
        if f["frame_index"] == idx: return f
    if not create: return None
    f = {"frame_index": idx, "timestamp_s": t}; data["frames"].append(f)
    data["frames"].sort(key=lambda r: r["frame_index"]); return f

def set_point(data, idx, t, who, x=None, y=None, status="visible"):
    assert who in WHO and status in STATUSES
    if status == "missing": x = y = None
    _frame(data, idx, t)[who] = {"x": None if x is None else round(float(x), 2),
                                 "y": None if y is None else round(float(y), 2), "status": status}

def clear_frame(data, idx):
    data["frames"] = [f for f in data["frames"] if f["frame_index"] != idx]

def labelled(data, idx):
    f = _frame(data, idx, None, create=False)
    return {k: f[k] for k in WHO if f and k in f}

def nearest_prior(data, idx):
    prior = [f for f in data["frames"] if f["frame_index"] < idx and any(k in f for k in WHO)]
    return prior[-1] if prior else None

def add_hit(data, idx, t, player, note=""):
    assert player in HIT_PLAYERS
    data["hits"] = [h for h in data["hits"] if h["frame_index"] != idx]
    data["hits"].append({"frame_index": idx, "timestamp_s": t, "player": player, "note": note})
    data["hits"].sort(key=lambda h: h["frame_index"])

def remove_hit(data, idx):
    n = len(data["hits"]); data["hits"] = [h for h in data["hits"] if h["frame_index"] != idx]; return n != len(data["hits"])

def save(data, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(data, indent=2), encoding="utf-8"); os.replace(tmp, path)

def load(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def validate(data, frame_times_s=None, tol=1e-3) -> list[str]:
    errs = []; w, h = data["coordinate_system"]["width"], data["coordinate_system"]["height"]
    seen = set()
    for f in data["frames"]:
        i = f["frame_index"]
        if i in seen: errs.append(f"duplicate frame {i}")
        seen.add(i)
        if frame_times_s is not None:
            if i >= len(frame_times_s): errs.append(f"frame {i} beyond clip"); continue
            if abs(frame_times_s[i] - f["timestamp_s"]) > tol: errs.append(f"frame {i}: timestamp does not match timeline")
        for k in WHO:
            p = f.get(k)
            if p is None: continue
            if p["status"] not in STATUSES: errs.append(f"frame {i} {k}: bad status")
            elif p["status"] == "missing":
                if p["x"] is not None or p["y"] is not None: errs.append(f"frame {i} {k}: missing needs null x,y")
            elif not (isinstance(p["x"], (int, float)) and isinstance(p["y"], (int, float)) and math.isfinite(p["x"]) and math.isfinite(p["y"])):
                errs.append(f"frame {i} {k}: needs numeric x,y")
            elif not (0 <= p["x"] <= w and 0 <= p["y"] <= h): errs.append(f"frame {i} {k}: outside the {w}x{h} frame")
    for hit in data["hits"]:
        if hit["player"] not in HIT_PLAYERS: errs.append(f"hit {hit['frame_index']}: bad player")
        if frame_times_s is not None and hit["frame_index"] < len(frame_times_s) and abs(frame_times_s[hit["frame_index"]] - hit["timestamp_s"]) > tol:
            errs.append(f"hit {hit['frame_index']}: timestamp does not match timeline")
    return errs
