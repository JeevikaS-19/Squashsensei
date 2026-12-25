"""Player detection and tracking (YOLO + ByteTrack via Ultralytics).

Purpose
    Find people in each frame and link them over time with track IDs.

Input
    A video, its ``timestamps.csv`` (from ingestion), a frame window, a model.

Output (``<out_dir>/``)
    ``player_tracks.csv``: video_id,frame,timestamp,track_id,x1,y1,x2,y2,confidence,status
    in ORIGINAL pixel coordinates; ``player_tracks_meta.json`` (model, params, versions).

Design choices
    * Frames come from our own sequential loader, so ``frame`` is the original
      index and ``timestamp`` is looked up from the ingestion timeline, never
      computed from fps.
    * No court filter here: every detected person is saved (umpire, spectators
      included) so filtering is a separate, inspectable step.
    * Only the 'person' class is kept. Status is always ``detected``; frames
      with no person simply have no rows (missing is never filled in).
    * Pretrained weights, no training. Model name and settings are recorded.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import ultralytics
from ultralytics import YOLO

from ..ingestion.video_loader import VideoSource

FIELDS = ["video_id", "frame", "timestamp", "track_id", "x1", "y1", "x2", "y2", "confidence", "status"]


def load_timeline(path: str | Path) -> dict[int, float]:
    with open(path) as f:
        return {int(r["frame_index"]): float(r["timestamp_s"]) for r in csv.DictReader(f)}


def run_player_tracking(video: str | Path, clip_id: str, timeline_csv: str | Path, out_dir: str | Path,
                        start_frame: int = 0, end_frame: int | None = None, model: str = "yolo11m.pt",
                        imgsz: int = 1280, conf: float = 0.25, tracker: str = "bytetrack.yaml",
                        device: str = "cpu") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    times = load_timeline(timeline_csv)
    yolo = YOLO(model)
    rows = 0
    out_csv = out_dir / "player_tracks.csv"
    with VideoSource(video) as src, open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for idx, frame in src.iter_frames(start_frame, end_frame):
            res = yolo.track(frame, persist=True, classes=[0], conf=conf, imgsz=imgsz,
                             tracker=tracker, device=device, verbose=False)[0]
            if res.boxes is None or res.boxes.id is None:
                continue
            for box, tid, c in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(), res.boxes.conf.tolist()):
                w.writerow([clip_id, idx, f"{times[idx]:.9f}", tid] + [f"{v:.2f}" for v in box] + [f"{c:.4f}", "detected"])
                rows += 1
    (out_dir / "player_tracks_meta.json").write_text(json.dumps({
        "clip_id": clip_id, "model": model, "imgsz": imgsz, "conf": conf, "tracker": tracker, "device": device,
        "frames": [start_frame, end_frame], "rows": rows, "ultralytics": ultralytics.__version__,
        "coordinates": "original stored frame pixels"}, indent=2))
    return out_csv
