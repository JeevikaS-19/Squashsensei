"""Hits, rallies, lets and server labels. Kept in a SEPARATE file from identity labels on purpose.

File: data/annotations/<clip_id>.shot_labels.json   (the ONLY label file method C may read)
  hits    : [{"frame_index","timestamp_s","click":{"x","y"} | null,"cannot_see":bool}]
            click = a click on the player who is swinging (original pixels). It says WHICH BOX swung, never whether that
            player is A or B: working that out is what method C has to do. "cannot_see" still counts in the hit order.
  rallies : [{"start_frame","timestamp_s","server":"A"|"B"}]   server = who hits first. The one place identity is given
            to C, because the count needs a starting point.
  lets    : [{"frame_index","timestamp_s"}]                  a let restarts the shot count.
Identity labels (who is A/B per frame) live in <clip_id>.identity_labels.json and are read ONLY by comparison/scoring.py.
"""
from __future__ import annotations
import json, os
from pathlib import Path

SCHEMA_VERSION = "1.0"

def new_file(clip_id, W, H):
    return {"schema_version": SCHEMA_VERSION, "clip_id": clip_id,
            "coordinate_system": {"reference": "original_decoded_frame_pixels", "origin": "top-left", "width": W, "height": H},
            "hits": [], "rallies": [], "lets": []}

def add_hit(d, idx, t, click=None):
    d["hits"] = [h for h in d["hits"] if h["frame_index"] != idx]
    d["hits"].append({"frame_index": idx, "timestamp_s": t, "click": None if click is None else {"x": round(float(click[0]), 2), "y": round(float(click[1]), 2)},
                      "cannot_see": click is None})
    d["hits"].sort(key=lambda h: h["frame_index"])

def add_rally(d, idx, t, server):
    assert server in ("A", "B")
    d["rallies"] = [r for r in d["rallies"] if r["start_frame"] != idx]
    d["rallies"].append({"start_frame": idx, "timestamp_s": t, "server": server}); d["rallies"].sort(key=lambda r: r["start_frame"])

def add_let(d, idx, t):
    d["lets"] = [x for x in d["lets"] if x["frame_index"] != idx] + [{"frame_index": idx, "timestamp_s": t}]; d["lets"].sort(key=lambda x: x["frame_index"])

def remove_at(d, idx):
    n = sum(len(d[k]) for k in ("hits", "rallies", "lets"))
    d["hits"] = [h for h in d["hits"] if h["frame_index"] != idx]; d["rallies"] = [r for r in d["rallies"] if r["start_frame"] != idx]
    d["lets"] = [x for x in d["lets"] if x["frame_index"] != idx]; return n != sum(len(d[k]) for k in ("hits", "rallies", "lets"))

def save(d, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=2), encoding="utf-8"); os.replace(tmp, path)

def load(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def validate(d, frame_times_s=None, tol=1e-3) -> list[str]:
    errs = []; W, H = d["coordinate_system"]["width"], d["coordinate_system"]["height"]
    for h in d["hits"]:
        if h["cannot_see"] != (h["click"] is None): errs.append(f"hit {h['frame_index']}: cannot_see and click disagree")
        if h["click"] and not (0 <= h["click"]["x"] <= W and 0 <= h["click"]["y"] <= H): errs.append(f"hit {h['frame_index']}: click outside the frame")
    for r in d["rallies"]:
        if r["server"] not in ("A", "B"): errs.append(f"rally {r['start_frame']}: server must be A or B")
    if frame_times_s is not None:
        for k, key in (("hits", "frame_index"), ("rallies", "start_frame"), ("lets", "frame_index")):
            for x in d[k]:
                if x[key] >= len(frame_times_s): errs.append(f"{k} frame {x[key]} beyond clip")
                elif abs(frame_times_s[x[key]] - x["timestamp_s"]) > tol: errs.append(f"{k} frame {x[key]}: timestamp does not match timeline")
    return errs
