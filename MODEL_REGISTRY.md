# Model registry

Phase 1 used no learned models. Phase 2 has started with pretrained models only. Nothing has been trained or fine-tuned.

| Component | Type | Version | Used for | Status |
| --- | --- | --- | --- | --- |
| OpenCV | Library (decoder) | 5.0.0 (this machine) | Decode frames, write PNG | In use |
| FFmpeg | Tool | 9.0.2 essentials build | Per-frame PTS, stream info | In use |
| YOLO11m (`yolo11m.pt`) | Pretrained COCO detector, class 'person' only | Ultralytics 8.4.254, weights from the v8.4.0 assets release | Player detection, imgsz 1280, conf 0.25, CPU | In use (clip 3, frames 0-299) |
| ByteTrack (Ultralytics default `bytetrack.yaml`) | Tracker | Ultralytics 8.4.254 | Link detections into track IDs | In use, default settings |
| Repeated-frame / cut heuristics | Hand-written rule | v1, thresholds in `configs/video.yaml` | Flag quality issues | In use, uncalibrated |
| yolo26n-reid (`yolo26n-reid.onnx`) | Pretrained ReID appearance encoder, 512-d embedding (onnxruntime via ultralytics ReID) | Ultralytics assets release v8.4.0, 9,873,245 bytes, sha256 8529c383197ae4c468eda535d1b165f8b4162cf17bf5fbcff49c7cb6455bc0bb, stored in methods/A_botsort/models/ | Method A only: embeds crops of cached person boxes for BoT-SORT with_reid, CPU | In use (people-tracking Method A) |

## Planned (not started, per `claude_docs/`)

| Task | Candidate | Phase | Notes |
| --- | --- | --- | --- |
| Player identity through overlaps | BoT-SORT + ReID, or shirt-colour relink | 2 | First ByteTrack run fragmented IDs, see PROJECT_STATUS |
| Pose | RTMPose Halpe-26 via rtmlib | 2 | MediaPipe as comparison; verify joint order |
| Ball | Pretrained TrackNet | 3 | Reported recall on tennis-trained model 0.45-0.48 (SquashSight); measure ours |
| Court | Manual homography | 1-2 | Not yet built |

When a model is added, record: name, source, version/commit, weights hash, input size, config, clips it was run on,
metrics with the clip split used, and date. Tool versions for each ingest are also stored in the manifest (`ingestion.tools`).
