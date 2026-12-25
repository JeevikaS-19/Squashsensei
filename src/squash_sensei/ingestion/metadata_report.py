"""Video metadata report with a clear list of video-quality and timing issues.

Purpose
    Answer, for one video: what is it, is its timeline trustworthy, and what
    could go wrong downstream (tracking, ball detection, speed estimates)?

Input
    Video path plus the pieces built elsewhere: :class:`StreamInfo`,
    :class:`OpenCVHeader`, :class:`FrameTimestamps`, quality summary, config.

Output
    A JSON-serialisable ``dict`` (``metadata_report.json``) and a readable
    Markdown rendering (``metadata_report.md``).

Design choices
    * Each source of a number is named (container vs. OpenCV vs. measured) so
      disagreements are visible instead of averaged away.
    * Every finding is an :class:`Issue` with a stable ``code`` and a severity:
      ``error`` (timeline/pixels not trustworthy), ``warning`` (likely to hurt
      tracking or timing), ``info`` (worth knowing).
    * Expectation checks (duration, resolution, fps) come from the project plan
      and ``configs/video.yaml``; they flag, they do not reject.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .ffmpeg_tools import StreamInfo, ffmpeg_version
from .timestamps import FrameTimestamps, Issue, TimingAnalysis
from .video_loader import OpenCVHeader


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def container_checks(
    stream: StreamInfo | None,
    header: OpenCVHeader,
    timing: TimingAnalysis,
    opencv_decoded: int,
    cfg: dict,
) -> list[Issue]:
    ex = cfg["expectations"]
    issues: list[Issue] = []

    # frame counts from three independent sources
    counts = {"opencv_header": header.declared_frame_count, "opencv_decoded": opencv_decoded,
              "timeline": timing.frame_count}
    if len(set(counts.values())) > 1:
        sev = "error" if opencv_decoded != timing.frame_count else "warning"
        issues.append(Issue(
            "FRAME_COUNT_MISMATCH", sev,
            "Frame counts disagree between sources: " + ", ".join(f"{k}={v}" for k, v in counts.items()) +
            (". Frame index -> timestamp mapping is unreliable." if sev == "error"
             else ". OpenCV's header count is only an estimate; decoded counts match."),
            counts))

    if stream:
        if stream.rotation_deg or header.orientation_meta_deg:
            deg = stream.rotation_deg or header.orientation_meta_deg
            issues.append(Issue(
                "ROTATION_METADATA", "warning",
                f"File carries a rotation tag ({deg} deg). Frames are kept in STORED orientation (not rotated); "
                "the displayed video is rotated relative to the pixel coordinates we use.",
                {"rotation_deg": deg}))
        if stream.sar and stream.sar[0] != stream.sar[1]:
            issues.append(Issue(
                "NON_SQUARE_PIXELS", "warning",
                f"Sample aspect ratio is {stream.sar[0]}:{stream.sar[1]}, so the stored pixels are not square; "
                "geometry measured in pixels is distorted relative to the displayed picture.",
                {"sar": list(stream.sar)}))
        if stream.interlaced:
            issues.append(Issue("INTERLACED", "warning", "Video is interlaced; fast motion shows combing.",
                                {"pix_fmt_detail": stream.pix_fmt_detail}))
        if stream.container_start_s and abs(stream.container_start_s) > 1e-3:
            issues.append(Issue("NONZERO_START_TIME", "info",
                                f"Container start time is {stream.container_start_s:.3f}s; timestamps are kept as stored.",
                                {"start_s": stream.container_start_s}))
        if stream.video_stream_count > 1:
            issues.append(Issue("MULTIPLE_VIDEO_STREAMS", "warning",
                                f"{stream.video_stream_count} video streams; only the first is used."))
        if (stream.width, stream.height) != (header.width, header.height) and not (stream.rotation_deg or 0):
            issues.append(Issue("RESOLUTION_MISMATCH", "error",
                                f"FFmpeg reports {stream.width}x{stream.height} but OpenCV decodes {header.width}x{header.height}.",
                                {"ffmpeg": [stream.width, stream.height], "opencv": [header.width, header.height]}))
        if stream.container_duration_s and timing.span_s is not None and timing.median_interval_s:
            # container duration should be last timestamp + one frame interval
            expected = timing.span_s + timing.median_interval_s
            if abs(stream.container_duration_s - expected) > max(0.1, 3 * timing.median_interval_s):
                issues.append(Issue(
                    "DURATION_MISMATCH", "warning",
                    f"Container says {stream.container_duration_s:.3f}s but frame timestamps span {expected:.3f}s.",
                    {"container_s": stream.container_duration_s, "timeline_s": expected}))

    duration = timing.span_s + (timing.median_interval_s or 0) if timing.span_s is not None else None
    if duration is not None and not (ex["min_duration_s"] <= duration <= ex["max_duration_s"]):
        issues.append(Issue(
            "DURATION_OUTSIDE_PLAN", "info",
            f"Duration {duration:.1f}s is outside the planned {ex['min_duration_s']}-{ex['max_duration_s']}s rally length.",
            {"duration_s": duration}))
    if min(header.width, header.height) < ex["min_short_side_px"]:
        issues.append(Issue(
            "LOW_RESOLUTION", "warning",
            f"Short side is {min(header.width, header.height)} px (< {ex['min_short_side_px']}). "
            "The ball is already only a few pixels wide at full-court distance.",
            {"width": header.width, "height": header.height}))
    fps = timing.mean_fps
    if fps and fps < ex["low_fps_threshold"]:
        issues.append(Issue(
            "LOW_FRAME_RATE_FOR_BALL", "info",
            f"{fps:.1f} fps: a fast ball can travel a large part of the court between frames, which limits ball tracking. "
            "Compare 60/120 fps if possible (architecture doc).",
            {"mean_fps": fps}))
    return issues


def build_report(
    video_path: str | Path,
    clip_id: str,
    header: OpenCVHeader,
    stream: StreamInfo | None,
    timestamps: FrameTimestamps,
    timing: TimingAnalysis,
    quality_summary: dict,
    issues: list[Issue],
) -> dict:
    p = Path(video_path)
    duration = (timing.span_s + (timing.median_interval_s or 0)) if timing.span_s is not None else None
    sev_order = {"error": 0, "warning": 1, "info": 2}
    issues = sorted(issues, key=lambda i: sev_order[i.severity])
    return {
        "clip_id": clip_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": {"name": p.name, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)},
        "video": {
            "width": header.width, "height": header.height,
            "coordinate_reference": "stored (decoded) pixel grid, origin top-left, unscaled, unrotated",
            "codec": stream.codec if stream else None,
            "profile": stream.profile if stream else None,
            "pix_fmt": stream.pix_fmt if stream else None,
            "sar": list(stream.sar) if stream and stream.sar else None,
            "rotation_deg": (stream.rotation_deg if stream else None) or header.orientation_meta_deg,
            "interlaced": stream.interlaced if stream else None,
            "video_bitrate_kbps": stream.video_bitrate_kbps if stream else None,
            "has_audio": bool(stream and stream.audio_stream_count),
        },
        "timing": {
            "timestamp_source": timestamps.source,
            "time_base": f"{timestamps.time_base.numerator}/{timestamps.time_base.denominator}" if timestamps.time_base else None,
            "frame_count": timing.frame_count,
            "duration_s": duration,
            "first_timestamp_s": timing.first_timestamp_s,
            "last_timestamp_s": timing.last_timestamp_s,
            "declared_fps_container": stream.declared_fps if stream else None,
            "declared_fps_opencv": header.declared_fps,
            "measured_mean_fps": timing.mean_fps,
            "measured_median_fps": timing.median_fps,
            "interval_ms": {
                "min": timing.min_interval_s * 1000 if timing.min_interval_s is not None else None,
                "median": timing.median_interval_s * 1000 if timing.median_interval_s is not None else None,
                "max": timing.max_interval_s * 1000 if timing.max_interval_s is not None else None,
            },
            "is_constant_frame_rate": timing.is_constant_rate,
        },
        "frame_counts": {
            "opencv_header_estimate": header.declared_frame_count,
            "opencv_decoded": quality_summary.get("decoded_frames_opencv"),
            "timeline": timing.frame_count,
        },
        "quality": quality_summary,
        "issues": [i.to_dict() for i in issues],
        "issue_counts": {s: sum(1 for i in issues if i.severity == s) for s in ("error", "warning", "info")},
        "tools": {"opencv": cv2.__version__, "ffmpeg": ffmpeg_version()},
    }


def render_markdown(report: dict) -> str:
    v, t, q = report["video"], report["timing"], report["quality"]
    L = [f"# Metadata report: {report['clip_id']}", "",
         f"- File: `{report['file']['name']}` ({report['file']['size_bytes']/1e6:.1f} MB), sha256 `{report['file']['sha256'][:16]}...`",
         f"- Generated: {report['generated_at']}", "", "## Video", "",
         f"- Resolution: **{v['width']}x{v['height']}** (stored pixel grid, unscaled; this is the coordinate reference)",
         f"- Codec: {v['codec']} ({v['profile']}), {v['pix_fmt']}, SAR {v['sar']}, rotation {v['rotation_deg']}, interlaced {v['interlaced']}",
         f"- Audio stream: {v['has_audio']}", "", "## Timing", "",
         f"- Timestamp source: **{t['timestamp_source']}** (time base {t['time_base']})",
         f"- Frames: **{t['frame_count']}**, duration **{t['duration_s']:.3f} s**" if t["duration_s"] is not None else f"- Frames: {t['frame_count']}",
         f"- Declared fps: container {t['declared_fps_container']}, OpenCV {t['declared_fps_opencv']}",
         f"- Measured fps: mean {t['measured_mean_fps']:.4f}, median {t['measured_median_fps']:.4f}" if t["measured_mean_fps"] else "- Measured fps: n/a",
         f"- Frame interval (ms): min {t['interval_ms']['min']:.3f} / median {t['interval_ms']['median']:.3f} / max {t['interval_ms']['max']:.3f}"
         if t["interval_ms"]["min"] is not None else "- Frame interval: n/a",
         f"- Constant frame rate: **{t['is_constant_frame_rate']}**", "",
         f"- Frame counts: {report['frame_counts']}", "", "## Content statistics", ""]
    if "repeated_frame_ratio" in q:
        L.append(f"- Repeated frames: {q['repeated_frame_count']} ({q['repeated_frame_ratio']:.1%}), longest run {q['longest_repeat_run']}")
    L += [f"- Median sharpness (Laplacian variance): {q['median_sharpness_laplacian_var']:.1f}",
          f"- Brightness range: {q['brightness_min']:.1f} - {q['brightness_max']:.1f}",
          f"- Possible cut frames: {q.get('possible_cut_frames', [])}", "",
          f"## Issues ({report['issue_counts']['error']} error, {report['issue_counts']['warning']} warning, {report['issue_counts']['info']} info)", ""]
    if not report["issues"]:
        L.append("None found.")
    for i in report["issues"]:
        L.append(f"- **{i['severity'].upper()}** `{i['code']}`: {i['message']}")
    L += ["", f"Tools: OpenCV {report['tools']['opencv']}, {report['tools']['ffmpeg']}", ""]
    return "\n".join(L)
