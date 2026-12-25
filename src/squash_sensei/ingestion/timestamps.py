"""Frame timestamp table and timing analysis.

Purpose
    Hold the authoritative timeline of a video (one timestamp per decoded frame,
    keyed by ORIGINAL frame index) and judge whether it is regular.

Input
    PTS values from FFmpeg (preferred), or OpenCV's POS_MSEC as a clearly
    labelled fallback.

Output
    :class:`FrameTimestamps` (the table, also written as ``timestamps.csv``) and
    :class:`TimingAnalysis` (interval statistics plus a list of :class:`Issue`).

Design choices
    * The frame index is the position in decode order, starting at 0, and is
      never renumbered; extraction strides and clip windows never change it.
    * Constant frame rate is something we test for, never assume. All later
      speed calculations must use these timestamps, not ``index / fps``.
    * Tolerances come from ``configs/video.yaml``; the analysis only reports,
      it never repairs or resamples the timeline.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

MAX_LISTED_EVENTS = 20


@dataclass
class Issue:
    """One video-quality or timing finding."""

    code: str
    severity: str  # "error" | "warning" | "info"
    message: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity, "message": self.message, "details": self.details}


@dataclass
class FrameTimestamps:
    """Timeline of the decoded frames. Index i is the i-th decoded frame (0-based)."""

    times_s: np.ndarray                    # float64, seconds
    pts: np.ndarray | None = None          # int64 in time_base units (None for fallback sources)
    time_base: Fraction | None = None
    source: str = "ffmpeg_pts"             # "ffmpeg_pts" | "opencv_pos_msec" | "nominal_fps_synthetic"

    def __len__(self) -> int:
        return int(len(self.times_s))

    def time_of(self, frame_index: int) -> float:
        return float(self.times_s[frame_index])

    @property
    def tick_s(self) -> float | None:
        return float(self.time_base) if self.time_base is not None else None

    @classmethod
    def from_pts(cls, pts: list[int], time_base: Fraction, source: str = "ffmpeg_pts") -> "FrameTimestamps":
        arr = np.asarray(pts, dtype=np.int64)
        times = np.array([float(p * time_base) for p in pts], dtype=np.float64)
        return cls(times_s=times, pts=arr, time_base=time_base, source=source)

    @classmethod
    def from_seconds(cls, times_s, source: str) -> "FrameTimestamps":
        return cls(times_s=np.asarray(times_s, dtype=np.float64), source=source)

    def write_csv(self, path: str | Path) -> None:
        """Write ``frame_index,pts,timestamp_s,delta_s`` for EVERY frame."""
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_index", "pts", "timestamp_s", "delta_s"])
            prev = None
            for i, t in enumerate(self.times_s):
                pts = "" if self.pts is None else int(self.pts[i])
                delta = "" if prev is None else f"{t - prev:.9f}"
                w.writerow([i, pts, f"{t:.9f}", delta])
                prev = t


@dataclass
class TimingAnalysis:
    frame_count: int
    first_timestamp_s: float | None
    last_timestamp_s: float | None
    span_s: float | None
    median_interval_s: float | None
    min_interval_s: float | None
    max_interval_s: float | None
    mean_fps: float | None                 # (N-1) / span
    median_fps: float | None               # 1 / median interval
    is_constant_rate: bool | None
    issues: list[Issue] = field(default_factory=list)
    gap_frames: list[int] = field(default_factory=list)       # frame index AFTER the gap
    burst_frames: list[int] = field(default_factory=list)
    non_increasing_frames: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "issues"}
        d["issues"] = [i.to_dict() for i in self.issues]
        return d


def analyze_timing(
    ts: FrameTimestamps,
    declared_fps: float | None = None,
    vfr_tolerance: float = 0.05,
    gap_factor: float = 1.5,
    burst_factor: float = 0.5,
    fps_mismatch_tolerance: float = 0.01,
) -> TimingAnalysis:
    """Measure interval regularity. Pure function of the timeline."""
    t = ts.times_s
    n = len(t)
    issues: list[Issue] = []
    if n < 2:
        issues.append(Issue("TOO_FEW_FRAMES", "error", f"Only {n} frame(s) decoded; timing cannot be assessed."))
        return TimingAnalysis(n, float(t[0]) if n else None, float(t[-1]) if n else None, None,
                              None, None, None, None, None, None, issues)

    d = np.diff(t)
    non_inc = np.where(d <= 0)[0] + 1
    pos = d[d > 0]
    median = float(np.median(pos)) if len(pos) else float("nan")
    span = float(t[-1] - t[0])

    # A deviation smaller than ~1.5 time-base ticks is rounding, not irregularity.
    tick = ts.tick_s or 0.0
    slack = max(vfr_tolerance * median, 1.5 * tick)
    gap_idx = np.where(d > max(gap_factor * median, median + slack))[0] + 1
    burst_idx = np.where((d > 0) & (d < burst_factor * median))[0] + 1
    deviating = np.abs(d - median) > slack
    is_constant = bool(not deviating.any() and len(non_inc) == 0)

    mean_fps = (n - 1) / span if span > 0 else None
    median_fps = 1.0 / median if median and median == median else None

    if len(non_inc):
        idx = [int(i) for i in non_inc[:MAX_LISTED_EVENTS]]
        issues.append(Issue(
            "NON_MONOTONIC_TIMESTAMPS", "error",
            f"{len(non_inc)} frame(s) have a timestamp equal to or earlier than the previous frame (first at frame {idx[0]}).",
            {"frame_indices": idx, "count": int(len(non_inc))}))
    if len(gap_idx):
        idx = [int(i) for i in gap_idx[:MAX_LISTED_EVENTS]]
        longest = float(d[gap_idx - 1].max())
        issues.append(Issue(
            "TIMING_GAPS", "warning",
            f"{len(gap_idx)} interval(s) are >{gap_factor}x the median ({median*1000:.2f} ms); longest {longest*1000:.1f} ms. "
            "Frames were dropped or the recording stalled; speeds across these frames are unreliable.",
            {"frame_indices_after_gap": idx, "count": int(len(gap_idx)), "longest_interval_s": longest}))
    if len(burst_idx):
        idx = [int(i) for i in burst_idx[:MAX_LISTED_EVENTS]]
        issues.append(Issue(
            "TIMING_BURSTS", "warning",
            f"{len(burst_idx)} interval(s) are <{burst_factor}x the median; frames arrive bunched together.",
            {"frame_indices": idx, "count": int(len(burst_idx))}))
    if not is_constant and not len(non_inc):
        issues.append(Issue(
            "VARIABLE_FRAME_RATE", "warning",
            f"Frame intervals vary (min {pos.min()*1000:.2f} ms, median {median*1000:.2f} ms, max {pos.max()*1000:.2f} ms). "
            "Use the per-frame timestamps, not frame_index / fps.",
            {"min_interval_s": float(pos.min()), "median_interval_s": median, "max_interval_s": float(pos.max())}))

    if declared_fps and mean_fps and abs(mean_fps - declared_fps) / declared_fps > fps_mismatch_tolerance:
        issues.append(Issue(
            "FPS_MISMATCH", "warning",
            f"Measured mean rate {mean_fps:.3f} fps differs from the declared {declared_fps:.3f} fps by more than "
            f"{fps_mismatch_tolerance:.0%}.",
            {"measured_mean_fps": mean_fps, "declared_fps": declared_fps}))

    if ts.source != "ffmpeg_pts":
        issues.append(Issue(
            "TIMESTAMP_SOURCE_FALLBACK", "warning",
            f"Timestamps come from '{ts.source}', not exact container PTS. Install FFmpeg for exact timing.",
            {"source": ts.source}))

    return TimingAnalysis(
        frame_count=n,
        first_timestamp_s=float(t[0]), last_timestamp_s=float(t[-1]), span_s=span,
        median_interval_s=median, min_interval_s=float(pos.min()) if len(pos) else None,
        max_interval_s=float(pos.max()) if len(pos) else None,
        mean_fps=mean_fps, median_fps=median_fps, is_constant_rate=is_constant, issues=issues,
        gap_frames=[int(i) for i in gap_idx], burst_frames=[int(i) for i in burst_idx],
        non_increasing_frames=[int(i) for i in non_inc],
    )
