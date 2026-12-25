"""Build the shared detection + pose cache for one clip. Runs the models ONCE; every method then only reads the cache.

Input : outputs/<clip>/players/person_detections.csv (YOLO11m person boxes, no tracking) and the video.
Output: outputs/<clip>/cache/detections.csv, poses.npz, cache_meta.json (see people/shared.py).
Pose  : RTMPose Halpe-26 (rtmlib, 'balanced' pose model, CPU) run on each cached box at least min_box_height_px_for_pose tall.
        Smaller boxes (spectators) get no pose; that is a compute saver, not the player rule.
Joints below their score are NOT removed or filled here: scores are stored and 'missing' is decided by thresholds in the methods.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import onnxruntime, rtmlib
from rtmlib import BodyWithFeet, RTMPose
from .shared import ROOT, load_config
from ..ingestion.video_loader import VideoSource

def build(clip_id: str, root=ROOT, with_pose=True):
    cfg = load_config(root / "configs" / "people.yaml"); spec = cfg["clips"][clip_id]; c = Path(root) / "outputs" / clip_id
    f0, f1 = spec["frames"]; det = pd.read_csv(c / "players" / "person_detections.csv")
    det = det[(det.frame >= f0) & (det.frame <= f1)].reset_index(drop=True); det.insert(0, "det_id", det.index)
    det = det.rename(columns={"timestamp": "timestamp_s"}).drop(columns=["video_id"])
    (c / "cache").mkdir(parents=True, exist_ok=True); det.to_csv(c / "cache" / "detections.csv", index=False)
    meta = {"clip_id": clip_id, "frames": [f0, f1], "n_detections": int(len(det)), "detector": json.loads((c / "players" / "person_detections.json").read_text()),
            "rtmlib": rtmlib.__version__ if hasattr(rtmlib, "__version__") else "0.0.16", "onnxruntime": onnxruntime.__version__,
            "pose_model": cfg["pose"]["model"], "min_box_height_px_for_pose": cfg["pose"]["min_box_height_px_for_pose"]}
    if with_pose:
        mode = BodyWithFeet.MODE["balanced"]; pose = RTMPose(mode["pose"], model_input_size=mode["pose_input_size"], backend="onnxruntime", device="cpu")
        meta["pose_model_url"] = mode["pose"]; minh = cfg["pose"]["min_box_height_px_for_pose"]
        tall = det[(det.y2 - det.y1) >= minh]; byf = {f: g for f, g in tall.groupby("frame")}
        ids, kp, ks = [], [], []; t0 = time.time()
        with VideoSource(spec["video"] if Path(spec["video"]).is_absolute() else Path(root) / spec["video"]) as s:
            for idx, frame in s.iter_frames(f0, f1 + 1):
                g = byf.get(idx)
                if g is None: continue
                k, sc = pose(frame, bboxes=g[["x1", "y1", "x2", "y2"]].values.tolist())
                ids += g.det_id.tolist(); kp.append(k); ks.append(sc)
                if idx % 100 == 0: print(f"{clip_id} frame {idx} {time.time()-t0:.0f}s", flush=True)
        np.savez_compressed(c / "cache" / "poses.npz", det_id=np.array(ids), kpts=np.concatenate(kp).astype(np.float32), kscores=np.concatenate(ks).astype(np.float32))
        meta.update(n_pose=len(ids), pose_seconds=round(time.time() - t0, 1))
    (c / "cache" / "cache_meta.json").write_text(json.dumps(meta, indent=2)); return meta

if __name__ == "__main__":
    print(build(sys.argv[1]))
