"""Find the stretches where the two players overlap or one box is lost. No identity is used or assigned.

Purpose: tell a human exactly where identity is at risk, so those stretches can be hand-labelled.
Input: person_detections.csv (+ the ingestion timeline for timestamps).
Output: a list of segments and ``overlaps.csv`` (segment_id,start_frame,end_frame,n_frames,start_s,end_s,duration_s,
        cause,peak_overlap,min_players_seen).
Definitions (all thresholds are parameters; defaults are first guesses, not tuned)
  * player candidate = person box at least ``min_height`` px tall (provisional stand-in for 'on the court';
    to be replaced by the confirmed court floor polygon).
  * overlap frame = fewer than 2 candidates (a player merged into the other or was missed)
                    OR the two highest-confidence candidates overlap: intersection / smaller box area >= ``iomin``.
  * segments = runs of overlap frames; gaps of up to ``merge_gap`` clear frames are bridged.
  * duration_s = end timestamp - start timestamp + one median frame interval (so a 1-frame segment is not 0 s).
"""
from __future__ import annotations
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

@dataclass
class Segment:
    segment_id: int; start_frame: int; end_frame: int; n_frames: int
    start_s: float; end_s: float; duration_s: float; cause: str; peak_overlap: float; min_players_seen: int

def iomin(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; m = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return inter / m if m > 0 else 0.0

def per_frame_state(det: pd.DataFrame, n_frames: int, min_height: float = 200.0):
    """Return arrays n_players[frame], overlap[frame] (0 if <2 players)."""
    d = det[(det.y2 - det.y1) >= min_height]
    n = np.zeros(n_frames, int); ov = np.zeros(n_frames)
    for f, g in d.groupby("frame"):
        n[f] = len(g)
        if len(g) >= 2:
            top = g.sort_values("confidence", ascending=False).head(2)[["x1","y1","x2","y2"]].values
            ov[f] = iomin(top[0], top[1])
    return n, ov

def find_segments(n, ov, times, iomin_thr=0.10, merge_gap=5) -> list[Segment]:
    bad = (n < 2) | (ov >= iomin_thr)
    runs, start = [], None
    for i, b in enumerate(bad):
        if b and start is None: start = i
        if not b and start is not None: runs.append([start, i - 1]); start = None
    if start is not None: runs.append([start, len(bad) - 1])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= merge_gap: merged[-1][1] = r[1]
        else: merged.append(r)
    dt = float(np.median(np.diff(times)))
    out = []
    for k, (a, b) in enumerate(merged, 1):
        lost = bool((n[a:b+1] < 2).any()); touch = bool((ov[a:b+1] >= iomin_thr).any())
        cause = "boxes_overlap+player_lost" if lost and touch else "player_lost" if lost else "boxes_overlap"
        out.append(Segment(k, a, b, b - a + 1, float(times[a]), float(times[b]), float(times[b] - times[a] + dt),
                           cause, float(ov[a:b+1].max()), int(n[a:b+1].min())))
    return out

def write_csv(segs: list[Segment], path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(Segment.__dataclass_fields__.keys())
        for s in segs: w.writerow([getattr(s, k) for k in Segment.__dataclass_fields__])
