"""Frame extraction that preserves original frame indices and timestamps.

Purpose
    Write selected frames to disk as images, each tied back to the source frame
    index and presentation time.

Input
    ``VideoSource``, ``FrameTimestamps``, an output directory, a selection
    (every Nth frame, optional start/end by index or time, optional max).

Output
    ``frames/frame_<index:06d>.png`` and ``frames_index.csv`` with
    ``frame_index,pts,timestamp_s,filename,width,height``.

Design choices
    * The filename and CSV use the ORIGINAL decoded frame index, never a
      running counter, so a stride of 10 yields 000000, 000010, 000020...
    * ``every`` is applied to the absolute index (``index % every == 0``), so
      two runs with different windows select the same frames.
    * Pixels are written exactly as decoded: no resize, crop or colour change.
      PNG is lossless. JPEG is offered but lossy and off by default.
    * If the number of decoded frames disagrees with the timeline length, the
      affected rows get an empty timestamp and the mismatch is returned rather
      than hidden.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from .timestamps import FrameTimestamps
from .video_loader import VideoSource


@dataclass
class ExtractionResult:
    out_dir: Path
    index_csv: Path
    frame_indices: list[int] = field(default_factory=list)
    decoded_count: int = 0
    timeline_count: int = 0
    count_mismatch: bool = False
    bytes_written: int = 0


def select_indices(
    n_frames: int,
    timestamps: FrameTimestamps | None,
    every: int = 1,
    start_frame: int | None = None,
    end_frame: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    max_frames: int | None = None,
) -> list[int]:
    """Choose original frame indices. ``end`` bounds are exclusive. Pure function."""
    if every < 1:
        raise ValueError("every must be >= 1")
    lo = start_frame if start_frame is not None else 0
    hi = end_frame if end_frame is not None else n_frames
    if timestamps is not None and len(timestamps):
        t = timestamps.times_s
        if start_s is not None:
            lo = max(lo, int((t < start_s).sum()))
        if end_s is not None:
            hi = min(hi, int((t < end_s).sum()))
    elif start_s is not None or end_s is not None:
        raise ValueError("Time bounds need a timestamp table.")
    idx = [i for i in range(max(lo, 0), min(hi, n_frames)) if i % every == 0]
    return idx[:max_frames] if max_frames else idx


def extract_frames(
    source: VideoSource,
    timestamps: FrameTimestamps,
    out_dir: str | Path,
    indices: list[int],
    image_format: str = "png",
    jpg_quality: int = 95,
) -> ExtractionResult:
    fmt = image_format.lower().lstrip(".")
    if fmt not in ("png", "jpg", "jpeg"):
        raise ValueError(f"Unsupported image format: {image_format}")
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    index_csv = out_dir / "frames_index.csv"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)] if fmt != "png" else [cv2.IMWRITE_PNG_COMPRESSION, 3]

    wanted = set(indices)
    last = max(indices) if indices else -1
    result = ExtractionResult(out_dir=out_dir, index_csv=index_csv, timeline_count=len(timestamps))
    rows = []
    for idx, frame in source.iter_frames(0, last + 1 if indices else 0):
        if idx not in wanted:
            continue
        name = f"frame_{idx:06d}.{'jpg' if fmt == 'jpeg' else fmt}"
        path = frames_dir / name
        if not cv2.imwrite(str(path), frame, params):
            raise OSError(f"Could not write {path}")
        result.bytes_written += path.stat().st_size
        has_ts = idx < len(timestamps)
        pts = "" if (not has_ts or timestamps.pts is None) else int(timestamps.pts[idx])
        ts = f"{timestamps.time_of(idx):.9f}" if has_ts else ""
        rows.append([idx, pts, ts, f"frames/{name}", frame.shape[1], frame.shape[0]])
        result.frame_indices.append(idx)

    with open(index_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_index", "pts", "timestamp_s", "filename", "width", "height"])
        w.writerows(rows)
    result.decoded_count = len(result.frame_indices)
    result.count_mismatch = bool(indices) and (len(result.frame_indices) != len(indices))
    return result
