"""End-to-end ingestion of one video.

Purpose
    The Phase 1 deliverable: give it an MP4, get a metadata report, extracted
    frames, a contact sheet, a manifest entry and a clear list of issues.

Input
    Video path, output root, optional human-supplied clip info, config.

Output (``<out_root>/<clip_id>/``)
    metadata_report.json / .md, timestamps.csv, frame_stats.csv,
    frames/ + frames_index.csv, contact_sheet.png / .json
    and ``<manifest_dir>/<clip_id>.json``.

Design choices
    * Orchestration only; each step lives in its own module and is testable alone.
    * The timeline is built once and reused by every step.
    * Failures in one optional step (e.g. FFmpeg missing) degrade to a
      fallback that is reported as an issue, never silently.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import load_config
from .dataset import manifest as mf
from .ingestion.contact_sheet import make_contact_sheet
from .ingestion.ffmpeg_tools import FFmpegError, StreamInfo, decode_timestamps, find_ffmpeg, probe_stream
from .ingestion.frame_extractor import extract_frames, select_indices
from .ingestion.metadata_report import build_report, container_checks, render_markdown
from .ingestion.quality import analyze_quality, compute_frame_stats
from .ingestion.timestamps import FrameTimestamps, Issue, analyze_timing
from .ingestion.video_loader import VideoSource


def make_clip_id(path: str | Path) -> str:
    stem = Path(path).stem.lower()
    return re.sub(r"[^a-z0-9._-]+", "_", stem).strip("_") or "clip"


def build_timeline(path: Path, source: VideoSource, stream: StreamInfo | None) -> tuple[FrameTimestamps, list[Issue]]:
    """Exact FFmpeg PTS when possible; otherwise an explicitly labelled fallback."""
    issues: list[Issue] = []
    if find_ffmpeg():
        try:
            dec = decode_timestamps(path, stream.time_base_den if stream else None)
            return FrameTimestamps.from_pts(dec.pts, dec.time_base), issues
        except FFmpegError as e:
            issues.append(Issue("FFMPEG_TIMESTAMPS_FAILED", "warning", f"FFmpeg timestamps failed: {e}"))
    else:
        issues.append(Issue("FFMPEG_UNAVAILABLE", "warning", "FFmpeg not found; using OpenCV timestamps (lower precision)."))
    # Fallback: OpenCV POS_MSEC read sequentially (rounded to ms)
    import cv2
    cap = cv2.VideoCapture(str(path))
    times = []
    while cap.grab():
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    if times and not (len(times) > 1 and times[-1] > 0):
        fps = source.header.declared_fps or 30.0
        return FrameTimestamps.from_seconds(np.arange(len(times)) / fps, "nominal_fps_synthetic"), issues
    return FrameTimestamps.from_seconds(times, "opencv_pos_msec"), issues


@dataclass
class IngestResult:
    clip_id: str
    out_dir: Path
    report: dict
    manifest_path: Path | None
    frames_written: int
    contact_sheet: Path | None


def ingest_video(
    video_path: str | Path,
    out_root: str | Path = "outputs",
    clip_id: str | None = None,
    config: dict | None = None,
    human: dict | None = None,
    manifest_dir: str | Path | None = "data/manifest/clips",
    project_root: str | Path = ".",
    every: int | None = None,
    image_format: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    max_frames: int | None = None,
    skip_frames: bool = False,
    sheet_tiles: int | None = None,
    sheet_columns: int | None = None,
    sheet_tile_width: int | None = None,
) -> IngestResult:
    cfg = config or load_config()
    video_path = Path(video_path)
    clip_id = clip_id or make_clip_id(video_path)
    out_dir = Path(out_root) / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)

    with VideoSource(video_path) as source:
        stream = None
        stream_issues: list[Issue] = []
        if find_ffmpeg():
            stream = probe_stream(video_path)
        timeline, timeline_issues = build_timeline(video_path, source, stream)
        timeline.write_csv(out_dir / "timestamps.csv")

        t = cfg["timing"]
        timing = analyze_timing(
            timeline, declared_fps=(stream.declared_fps if stream and stream.declared_fps else source.header.declared_fps),
            vfr_tolerance=t["vfr_tolerance"], gap_factor=t["gap_factor"], burst_factor=t["burst_factor"],
            fps_mismatch_tolerance=t["fps_mismatch_tolerance"])

        q = cfg["quality"]
        stats = compute_frame_stats(source, q["analysis_width"])
        stats.write_csv(out_dir / "frame_stats.csv", timeline.times_s)
        quality_summary, quality_issues = analyze_quality(
            stats, q["duplicate_diff_threshold"], q["duplicate_ratio_warn"], q["scene_cut_diff_threshold"])

        issues = (stream_issues + timeline_issues + timing.issues + quality_issues +
                  container_checks(stream, source.header, timing, stats.decoded_count, cfg))
        report = build_report(video_path, clip_id, source.header, stream, timeline, timing, quality_summary, issues)
        (out_dir / "metadata_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "metadata_report.md").write_text(render_markdown(report), encoding="utf-8")

        frames_written = 0
        artifacts = {"metadata_report": "metadata_report.json", "timestamps": "timestamps.csv",
                     "frame_stats": "frame_stats.csv"}
        if not skip_frames:
            fcfg = cfg["frames"]
            idx = select_indices(len(timeline), timeline, every=every or fcfg["every"],
                                 start_s=start_s, end_s=end_s, max_frames=max_frames)
            ext = extract_frames(source, timeline, out_dir, idx, image_format or fcfg["format"], fcfg["jpg_quality"])
            frames_written = len(ext.frame_indices)
            artifacts.update({"frames_dir": "frames", "frames_index": "frames_index.csv"})

        sc = cfg["contact_sheet"]
        sheet_path = out_dir / "contact_sheet.png"
        make_contact_sheet(source, timeline, sheet_path, title=clip_id,
                           tiles=sheet_tiles or sc["tiles"], columns=sheet_columns or sc["columns"],
                           tile_width=sheet_tile_width or sc["tile_width"])
        artifacts.update({"contact_sheet": "contact_sheet.png", "contact_sheet_map": "contact_sheet.json"})
        artifacts = {k: f"{out_dir.as_posix()}/{v}" for k, v in artifacts.items()}

    manifest_path = None
    if manifest_dir is not None:
        entry = mf.build_entry(report, artifacts, Path(project_root), video_path, human)
        manifest_path = mf.save_entry(entry, manifest_dir)
    return IngestResult(clip_id, out_dir, report, manifest_path, frames_written, sheet_path)
