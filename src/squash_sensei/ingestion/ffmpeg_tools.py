"""FFmpeg wrapper: stream metadata and exact per-frame presentation timestamps.

Purpose
    OpenCV is good at decoding frames but poor at timing: ``CAP_PROP_POS_MSEC``
    is rounded and ``CAP_PROP_FPS`` is just a nominal number. FFmpeg exposes the
    real presentation timestamp (PTS) of every decoded frame, which is what we
    need because the project must not assume a constant frame rate.

Input
    Path to a video file. Needs an ``ffmpeg`` executable (PATH, or the
    ``SQUASH_FFMPEG`` environment variable). ``ffprobe`` is NOT required: stream
    info is parsed from ``ffmpeg -i`` and timestamps from the ``showinfo`` filter.

Output
    :class:`StreamInfo` (container + first video stream) and
    :class:`DecodedTimestamps` (integer PTS + time base, one entry per decoded frame).

Design choices
    * ``-fps_mode passthrough`` so FFmpeg never duplicates or drops frames to
      force a constant rate; we see the timeline exactly as stored.
    * PTS is kept as an integer in the stream time base and converted to seconds
      with exact fractions, because ``showinfo`` prints ``pts_time`` with only
      ~6 significant digits.
    * Nothing is written to disk and nothing is re-encoded (``-f null``).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path


class FFmpegError(RuntimeError):
    """FFmpeg is missing or failed in a way we cannot recover from."""


def find_ffmpeg() -> str | None:
    """Return the ffmpeg executable path, or None when it is not available."""
    env = os.environ.get("SQUASH_FFMPEG")
    if env and Path(env).exists():
        return env
    return shutil.which("ffmpeg")


def ffmpeg_version() -> str | None:
    exe = find_ffmpeg()
    if not exe:
        return None
    out = subprocess.run([exe, "-version"], capture_output=True, text=True, errors="replace")
    first = (out.stdout or out.stderr).splitlines()
    return first[0].strip() if first else None


@dataclass
class StreamInfo:
    """What FFmpeg reports about the container and its first video stream."""

    container_duration_s: float | None = None
    container_start_s: float | None = None
    container_bitrate_kbps: float | None = None
    video_stream_count: int = 0
    audio_stream_count: int = 0
    codec: str | None = None
    profile: str | None = None
    pix_fmt: str | None = None
    pix_fmt_detail: str | None = None
    width: int | None = None
    height: int | None = None
    sar: tuple[int, int] | None = None
    dar: tuple[int, int] | None = None
    video_bitrate_kbps: float | None = None
    declared_fps: float | None = None          # "fps" field: average frame rate
    declared_tbr: float | None = None          # "tbr": guessed real base frame rate
    time_base_den: int | None = None           # "tbn": stream time base is 1/tbn
    rotation_deg: float | None = None          # from display-matrix side data
    interlaced: bool | None = None
    raw_video_line: str | None = None


@dataclass
class DecodedTimestamps:
    """Presentation time of every decoded frame, in decode (= display) order."""

    pts: list[int] = field(default_factory=list)
    time_base: Fraction = Fraction(1, 1)

    def times_s(self) -> list[float]:
        return [float(p * self.time_base) for p in self.pts]


def _num(token: str) -> float:
    """Parse FFmpeg numbers such as ``30``, ``29.97`` or ``30k``."""
    token = token.strip()
    if token.endswith("k"):
        return float(token[:-1]) * 1000.0
    return float(token)


def _hms_to_s(text: str) -> float:
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_stream_info(stderr: str) -> StreamInfo:
    """Parse the text FFmpeg prints for ``ffmpeg -i file`` (pure function, unit-testable)."""
    info = StreamInfo()

    m = re.search(r"Duration:\s*(\d+:\d+:[\d.]+)\s*,\s*start:\s*(-?[\d.]+)\s*,\s*bitrate:\s*([\d.]+)\s*kb/s", stderr)
    if m:
        info.container_duration_s = _hms_to_s(m.group(1))
        info.container_start_s = float(m.group(2))
        info.container_bitrate_kbps = float(m.group(3))
    else:
        m = re.search(r"Duration:\s*(\d+:\d+:[\d.]+)", stderr)
        if m:
            info.container_duration_s = _hms_to_s(m.group(1))

    video_lines = [ln for ln in stderr.splitlines() if re.search(r"Stream #\d+:\d+.*: Video:", ln)]
    info.video_stream_count = len(video_lines)
    info.audio_stream_count = len([ln for ln in stderr.splitlines() if re.search(r"Stream #\d+:\d+.*: Audio:", ln)])
    if not video_lines:
        return info

    line = video_lines[0]
    info.raw_video_line = line.strip()
    m = re.search(r"Video:\s*([\w\-]+)(?:\s*\(([^)]*)\))?", line)
    if m:
        info.codec = m.group(1)
        info.profile = m.group(2)
    m = re.search(r",\s*([a-z][a-z0-9_]*)(?:\(([^)]*)\))?,\s*(\d+)x(\d+)", line)
    if m:
        info.pix_fmt = m.group(1)
        info.pix_fmt_detail = m.group(2)
        info.width, info.height = int(m.group(3)), int(m.group(4))
        detail = (m.group(2) or "").lower()
        if "progressive" in detail:
            info.interlaced = False
        elif any(k in detail for k in ("top first", "bottom first", "tff", "bff", "interlaced")):
            info.interlaced = True
    m = re.search(r"SAR\s*(\d+):(\d+)", line)
    if m:
        info.sar = (int(m.group(1)), int(m.group(2)))
    m = re.search(r"DAR\s*(\d+):(\d+)", line)
    if m:
        info.dar = (int(m.group(1)), int(m.group(2)))
    m = re.search(r",\s*([\d.]+)\s*kb/s", line)
    if m:
        info.video_bitrate_kbps = float(m.group(1))
    m = re.search(r"([\d.]+k?)\s*fps", line)
    if m:
        info.declared_fps = _num(m.group(1))
    m = re.search(r"([\d.]+k?)\s*tbr", line)
    if m:
        info.declared_tbr = _num(m.group(1))
    m = re.search(r"([\d.]+k?)\s*tbn", line)
    if m:
        info.time_base_den = int(round(_num(m.group(1))))
    m = re.search(r"rotation of\s*(-?[\d.]+)\s*degrees", stderr)
    if m:
        info.rotation_deg = float(m.group(1))
    return info


_SHOWINFO = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+|NOPTS)\s+pts_time:\s*(\S+)")


def parse_showinfo(stderr: str, time_base_den: int | None) -> DecodedTimestamps:
    """Extract per-frame PTS from ``showinfo`` output (pure function, unit-testable)."""
    pts: list[int] = []
    approx_s: list[float] = []
    for ln in stderr.splitlines():
        if "Parsed_showinfo" not in ln:
            continue
        m = _SHOWINFO.search(ln)
        if not m:
            continue
        if m.group(2) == "NOPTS":
            raise FFmpegError("Frame without a presentation timestamp (pts:NOPTS); cannot build a trustworthy timeline.")
        pts.append(int(m.group(2)))
        try:
            approx_s.append(float(m.group(3)))
        except ValueError:
            approx_s.append(float("nan"))

    if time_base_den:
        tb = Fraction(1, time_base_den)
    else:
        tb = _infer_time_base(pts, approx_s)
    return DecodedTimestamps(pts=pts, time_base=tb)


def _infer_time_base(pts: list[int], approx_s: list[float]) -> Fraction:
    """Fallback when ``tbn`` was not parsed: derive 1/N from a late frame's pts and pts_time."""
    for p, t in reversed(list(zip(pts, approx_s))):
        if p > 0 and t == t and t > 0:
            return Fraction(1, max(1, int(round(p / t))))
    return Fraction(1, 1000)


def probe_stream(path: str | Path) -> StreamInfo:
    exe = find_ffmpeg()
    if not exe:
        raise FFmpegError("ffmpeg not found (install it, add it to PATH, or set SQUASH_FFMPEG).")
    proc = subprocess.run(
        [exe, "-hide_banner", "-nostdin", "-i", str(path)],
        capture_output=True, text=True, errors="replace",
    )
    return parse_stream_info(proc.stderr)


def decode_timestamps(path: str | Path, time_base_den: int | None = None, timeout_s: float = 600.0) -> DecodedTimestamps:
    """Decode the first video stream with FFmpeg (no output written) and return every frame's PTS."""
    exe = find_ffmpeg()
    if not exe:
        raise FFmpegError("ffmpeg not found (install it, add it to PATH, or set SQUASH_FFMPEG).")
    proc = subprocess.run(
        [exe, "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0", "-an",
         "-fps_mode", "passthrough", "-vf", "showinfo", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace", timeout=timeout_s,
    )
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.splitlines()[-5:])
        raise FFmpegError(f"ffmpeg failed decoding {path} (exit {proc.returncode}):\n{tail}")
    result = parse_showinfo(proc.stderr, time_base_den)
    if not result.pts:
        raise FFmpegError(f"ffmpeg decoded no video frames from {path}.")
    return result
