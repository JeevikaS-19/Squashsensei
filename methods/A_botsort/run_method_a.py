"""Method A: Ultralytics BoT-SORT (with_reid True, external ReID encoder, GMC none) on the CACHED detections.
Usage: python run_method_a.py <clip_id> [--allow-unconfirmed]
Reads cache + video frames only (frames are cropped by the ReID encoder; no detector, no pose model is run)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE)]
from squash_sensei.people import shared
from squash_sensei.ingestion.video_loader import VideoSource
from method_a import Dets, Assigner
import ultralytics
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import IterableSimpleNamespace

COL = {"A": (0, 0, 255), "B": (255, 0, 0)}   # BGR: A red, B blue


def make_tracker():
    cfg = yaml.safe_load((HERE / "botsort.yaml").read_text()); cfg["model"] = str(HERE / cfg["model"])
    return BOTSORT(IterableSimpleNamespace(**cfg))


def run(clip_id: str, allow_unconfirmed=False):
    t0 = time.time()
    clip = shared.load_clip(clip_id, allow_unconfirmed=allow_unconfirmed)
    pf = shared.player_frames(clip); f0, f1 = clip.frame_range
    det = clip.det; byf = {f: g for f, g in det.groupby("frame")}
    trk = make_tracker(); asg = Assigner(); rows, per_frame, id_seen = [], {}, {}
    with VideoSource(clip.video if clip.video.is_absolute() else ROOT / clip.video) as s:
        for f, img in s.iter_frames(f0, f1 + 1):
            g = byf.get(f)
            tid_of = {}
            if g is not None:
                out = trk.update(Dets(g[["x1", "y1", "x2", "y2"]].values, g["confidence"].values), img)
                ids = g["det_id"].values
                for r in out: tid_of[int(ids[int(r[7])])] = int(r[4])
            else:
                trk.update(Dets(np.zeros((0, 4)), np.zeros(0)), img)
            for t in tid_of.values(): id_seen[t] = id_seen.get(t, 0) + 1
            cands = [c for c in pf[f] if c.det_id in tid_of]
            obs = [(tid_of[c.det_id], (c.floor_x, c.floor_y)) for c in cands]
            res = asg.step(f, obs); per_frame[f] = {}
            for p in "AB":
                if p in res:
                    c = cands[res[p]]; per_frame[f][p] = c
                    rows.append(dict(clip_id=clip_id, frame=f, player=p, det_id=c.det_id, floor_x=c.floor_x, floor_y=c.floor_y, state="tracked", confidence=c.confidence))
                else:
                    rows.append(dict(clip_id=clip_id, frame=f, player=p, det_id=None, floor_x=None, floor_y=None, state="missing", confidence=None))
            if f % 100 == 0: print(f"{clip_id} frame {f} {time.time()-t0:.0f}s", flush=True)
    od = HERE / "output" / clip_id; shared.write_tracks(rows, od / "people_tracks.csv")
    miss = {p: [r["frame"] for r in rows if r["player"] == p and r["state"] == "missing"] for p in "AB"}
    meta = {"clip_id": clip_id, "court_status": clip.court_status, "allow_unconfirmed": allow_unconfirmed, "frames": [f0, f1],
            "seconds": round(time.time() - t0, 1), "ultralytics": ultralytics.__version__, "n_track_ids_total": len(id_seen),
            "missing_frames": {p: len(v) for p, v in miss.items()}, "assignment_log": asg.log}
    (od / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    overlay(clip, per_frame, od / "overlay.mp4"); return meta


def overlay(clip, per_frame, path):
    cap = cv2.VideoCapture(str(clip.video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30; W = int(cap.get(3)); H = int(cap.get(4)); cap.release()
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    with VideoSource(clip.video) as s:
        for f, img in s.iter_frames(clip.frame_range[0], clip.frame_range[1] + 1):
            img = img.copy()
            for i, p in enumerate("AB"):
                c = per_frame[f].get(p)
                if c is None: cv2.putText(img, f"{p}: missing", (20, 40 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1, COL[p], 2); continue
                x1, y1, x2, y2 = map(int, c.box); cv2.rectangle(img, (x1, y1), (x2, y2), COL[p], 3)
                cv2.putText(img, f"{p} tracked", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COL[p], 2)
            cv2.putText(img, f"A BoT-SORT+ReID  frame {f}", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            w.write(img)
    w.release()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("clip_id"); ap.add_argument("--allow-unconfirmed", action="store_true"); a = ap.parse_args()
    print(json.dumps(run(a.clip_id, a.allow_unconfirmed), indent=1, default=str)[:3000])
