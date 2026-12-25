"""Scoring for people-tracking methods. THE ONLY CODE ALLOWED TO READ THE IDENTITY (A/B) LABELS.

Truth: each hand label is a click on a player's mid-hip. It is matched to the cached detection whose hip joint
(Halpe 'hip', or the box centre when the hip was not seen) is nearest to the click, among the shared player candidates in that frame.
A label that cannot be matched, or maps both A and B to the same box, is not scored ("cannot tell").

Per (frame, player) outcome for a method, against truth detection T_P and the other player's truth detection T_Q:
  right     method's detection for P is T_P and state is tracked
  swapped   method's detection for P is T_Q         (worse than uncertain)
  uncertain method says state=uncertain
  missing   method says state=missing
  wrong     anything else (another box, or no box)
Per overlap: take the nearest labelled frame AFTER the overlap (within ``window`` frames). Outcome:
  right      both players right
  swapped    at least one player swapped
  uncertain  nothing swapped or wrong but some player uncertain/missing
  wrong      otherwise
  no_label   no usable labelled frame after the overlap
  started_wrong  the nearest labelled frame BEFORE the overlap was already not right (the method is not blamed for the overlap)
All outputs are counts, as asked. Three short clips find problems; they do not prove which method is best.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd

HIP = 19   # Halpe-26 'hip' (mid-hip)

def _anchor(clip, c):
    if clip.has_pose(c.det_id) and clip.kscores[c.det_id][HIP] >= 0.3: return tuple(clip.kpts[c.det_id][HIP])
    x1, y1, x2, y2 = c.box; return ((x1 + x2) / 2, y1 + 0.55 * (y2 - y1))

def truth_from_labels(clip, labels: dict, candidates_by_frame: dict, max_dist_frac=0.35) -> dict:
    """{frame: {"A": det_id, "B": det_id}} using only labelled frames where both players map to different boxes."""
    out = {}
    for f in labels["frames"]:
        i = f["frame_index"]; cands = candidates_by_frame.get(i, []); t = {}
        for who in ("A", "B"):
            p = f.get(who)
            if not p or p["status"] == "missing" or not cands: continue
            best = min(cands, key=lambda c: np.hypot(*(np.array(_anchor(clip, c)) - [p["x"], p["y"]])))
            h = best.box[3] - best.box[1]
            if np.hypot(*(np.array(_anchor(clip, best)) - [p["x"], p["y"]])) <= max_dist_frac * h: t[who] = best.det_id
        if len(t) == 2 and t["A"] == t["B"]: continue
        if t: out[i] = t
    return out

def _row(tracks: pd.DataFrame):
    return {(int(r.frame), r.player): (None if pd.isna(r.det_id) else int(r.det_id), r.state) for r in tracks.itertuples()}

def player_outcome(row, truth_p, truth_q):
    det, state = row if row else (None, "missing")
    if state == "missing": return "missing"
    if state == "uncertain": return "uncertain"
    if det is not None and det == truth_p: return "right"
    if truth_q is not None and det == truth_q: return "swapped"
    return "wrong"

def frame_outcome(rows, f, truth_f):
    outs = {}
    for P, Q in (("A", "B"), ("B", "A")):
        if P in truth_f: outs[P] = player_outcome(rows.get((f, P)), truth_f[P], truth_f.get(Q))
    return outs

def overall(outs: dict) -> str:
    v = list(outs.values())
    if not v: return "no_label"
    if all(x == "right" for x in v): return "right"
    if "swapped" in v: return "swapped"
    if "wrong" in v: return "wrong"
    return "uncertain"

def letter_mapping(tracks: pd.DataFrame, truth: dict) -> str:
    """Methods may name their two players either way round (A = 'first ID seen' in method A, 'lower floor_x' in method B).
    The name is arbitrary at the start, so we fix it ONCE using the earliest labelled frame, which precedes any overlap's effect:
    'identity' if the method's A is the labelled A there, 'flipped' if its A is the labelled B. Never re-decided later, so a real swap is still a swap."""
    rows = _row(tracks)
    for f in sorted(truth):
        t = truth[f]
        hits = [(P, rows.get((f, P))) for P in ("A", "B") if P in t]
        v = [(1 if (r and r[0] == t[P]) else (-1 if (r and r[0] == t.get("B" if P == "A" else "A")) else 0)) for P, r in hits]
        if sum(v) > 0: return "identity"
        if sum(v) < 0: return "flipped"
    return "identity"

def score_method(tracks: pd.DataFrame, truth: dict, overlaps: list[dict], window: int = 30, run_seconds=None, fix_letters: bool = False) -> dict:
    mapping = letter_mapping(tracks, truth) if fix_letters else "identity"
    if mapping == "flipped": tracks = tracks.assign(player=tracks.player.map({"A": "B", "B": "A"}))
    rows = _row(tracks); in_ov = lambda f: any(o["start_frame"] <= f <= o["end_frame"] for o in overlaps)
    pf = {"inside_overlap": {}, "outside_overlap": {}}
    frames_right = {"inside_overlap": 0, "outside_overlap": 0}; frames_scored = {"inside_overlap": 0, "outside_overlap": 0}
    for f, t in sorted(truth.items()):
        outs = frame_outcome(rows, f, t); key = "inside_overlap" if in_ov(f) else "outside_overlap"
        for P, o in outs.items(): pf[key][o] = pf[key].get(o, 0) + 1
        if len(t) == 2:
            frames_scored[key] += 1; frames_right[key] += overall(outs) == "right"
    ov_counts = {k: 0 for k in ("right", "swapped", "uncertain", "wrong", "no_label", "started_wrong")}; per_ov = []; longest = 0
    lab = sorted(truth)
    for o in overlaps:
        after = next((f for f in lab if o["end_frame"] < f <= o["end_frame"] + window), None)
        before = next((f for f in reversed(lab) if o["start_frame"] > f >= o["start_frame"] - window), None)
        if after is None: res = "no_label"
        elif before is not None and overall(frame_outcome(rows, before, truth[before])) != "right": res = "started_wrong"
        else: res = overall(frame_outcome(rows, after, truth[after]))
        ov_counts[res] += 1; per_ov.append({**o, "outcome": res, "after_frame": after, "before_frame": before})
        if res == "right": longest = max(longest, o["n_frames"])
    miss = tracks[tracks.state == "missing"]
    return {"letter_mapping": mapping, "player_frame_outcomes": pf, "labelled_frames_both_players_right": frames_right, "labelled_frames_scored": frames_scored,
            "overlap_outcomes": ov_counts, "overlaps": per_ov, "longest_overlap_right_frames": longest,
            "frames_with_a_missing_player": int(miss.frame.nunique()), "missing_rows": {p: int((miss.player == p).sum()) for p in ("A", "B")},
            "uncertain_rows": int((tracks.state == "uncertain").sum()), "rows": int(len(tracks)), "run_seconds": run_seconds,
            "n_truth_frames": len(truth)}
