"""Per-frame person detections WITHOUT any tracking or identity.

Purpose: a plain record of every person box in every frame, used to find where players overlap.
Input: video, ingestion timeline. Output: person_detections.csv
  video_id,frame,timestamp,x1,y1,x2,y2,confidence   (original pixel coordinates; one row per box)
Design: frames come from the sequential loader so ``frame`` is the original index; no IDs are assigned,
so nothing here can be wrong about identity. Frames with no person have no rows.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import ultralytics
from ultralytics import YOLO
from ..ingestion.video_loader import VideoSource
from .player_tracker import load_timeline

def run_person_detection(video, clip_id, timeline_csv, out_csv, start_frame=0, end_frame=None,
                         model="yolo11m.pt", imgsz=1280, conf=0.25, device="cpu") -> Path:
    times = load_timeline(timeline_csv); yolo = YOLO(model); out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True); n = 0
    with VideoSource(video) as src, open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video_id","frame","timestamp","x1","y1","x2","y2","confidence"])
        for idx, frame in src.iter_frames(start_frame, end_frame):
            r = yolo.predict(frame, classes=[0], conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                w.writerow([clip_id, idx, f"{times[idx]:.9f}"] + [f"{v:.2f}" for v in b] + [f"{c:.4f}"]); n += 1
            if idx % 50 == 0: f.flush()
    out_csv.with_suffix(".json").write_text(json.dumps({"clip_id":clip_id,"model":model,"imgsz":imgsz,"conf":conf,
        "device":device,"rows":n,"ultralytics":ultralytics.__version__}, indent=2))
    return out_csv
