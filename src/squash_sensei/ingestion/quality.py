"""Per-frame content statistics for video-quality checks.

Purpose
    Detect problems that header metadata cannot show: repeated frames (the
    recorder wrote the same picture twice, so the effective frame rate is lower
    than declared), abrupt cuts or replays, and how many frames OpenCV really
    decodes.

Input
    A :class:`VideoSource`.

Output
    ``FrameStats`` (one row per decoded frame) and a list of :class:`Issue`.

Design choices
    * Statistics are computed on a small grayscale COPY used only for analysis.
      That copy is never written to disk and never replaces the source frame.
    * ``mean_abs_diff`` is the mean absolute grey difference to the previous
      frame on a 0-255 scale. The thresholds are heuristics set in
      ``configs/video.yaml``, not validated detectors; they flag candidates for
      a human to check on the contact sheet.
    * Sharpness (variance of the Laplacian) is reported for comparison between
      clips only. No pass/fail threshold is applied because none is calibrated.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .timestamps import MAX_LISTED_EVENTS, Issue
from .video_loader import VideoSource


@dataclass
class FrameStats:
    mean_abs_diff: np.ndarray      # float; element 0 is NaN (no previous frame)
    sharpness: np.ndarray          # variance of Laplacian on grey frame
    brightness: np.ndarray         # mean grey level
    decoded_count: int
    dimension_mismatches: list[int]

    def write_csv(self, path: str | Path, times_s: np.ndarray | None = None) -> None:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_index", "timestamp_s", "mean_abs_diff", "sharpness", "brightness"])
            for i in range(self.decoded_count):
                t = "" if times_s is None or i >= len(times_s) else f"{times_s[i]:.9f}"
                d = "" if np.isnan(self.mean_abs_diff[i]) else f"{self.mean_abs_diff[i]:.4f}"
                w.writerow([i, t, d, f"{self.sharpness[i]:.2f}", f"{self.brightness[i]:.2f}"])


def compute_frame_stats(source: VideoSource, analysis_width: int = 160) -> FrameStats:
    diffs: list[float] = []
    sharp: list[float] = []
    bright: list[float] = []
    mismatches: list[int] = []
    prev_small = None
    exp_w, exp_h = source.header.width, source.header.height
    for idx, frame in source.iter_frames():
        if frame.shape[1] != exp_w or frame.shape[0] != exp_h:
            mismatches.append(idx)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        bright.append(float(gray.mean()))
        scale = analysis_width / gray.shape[1]
        small = cv2.resize(gray, (analysis_width, max(1, int(round(gray.shape[0] * scale)))),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        diffs.append(float("nan") if prev_small is None else float(np.abs(small - prev_small).mean()))
        prev_small = small
    return FrameStats(np.array(diffs), np.array(sharp), np.array(bright), len(diffs), mismatches)


def analyze_quality(
    stats: FrameStats,
    duplicate_diff_threshold: float = 0.02,
    duplicate_ratio_warn: float = 0.05,
    scene_cut_diff_threshold: float = 20.0,
) -> tuple[dict, list[Issue]]:
    issues: list[Issue] = []
    d = stats.mean_abs_diff[1:] if stats.decoded_count > 1 else np.array([])
    summary: dict = {
        "decoded_frames_opencv": stats.decoded_count,
        "median_sharpness_laplacian_var": float(np.median(stats.sharpness)) if stats.decoded_count else None,
        "brightness_min": float(stats.brightness.min()) if stats.decoded_count else None,
        "brightness_max": float(stats.brightness.max()) if stats.decoded_count else None,
        "thresholds": {"duplicate_diff": duplicate_diff_threshold, "scene_cut_diff": scene_cut_diff_threshold},
    }
    if len(d):
        dup_mask = d < duplicate_diff_threshold
        ratio = float(dup_mask.mean())
        # longest run of consecutive repeats
        longest = run = 0
        for v in dup_mask:
            run = run + 1 if v else 0
            longest = max(longest, run)
        summary.update({"repeated_frame_ratio": ratio, "repeated_frame_count": int(dup_mask.sum()),
                        "longest_repeat_run": longest, "median_mean_abs_diff": float(np.median(d))})
        if ratio > duplicate_ratio_warn:
            issues.append(Issue(
                "REPEATED_FRAMES", "warning",
                f"{ratio:.1%} of frames are near-identical to the previous frame (longest run {longest}). "
                "The effective frame rate is lower than declared; motion between real updates spans several frames.",
                {"ratio": ratio, "count": int(dup_mask.sum()), "longest_run": longest}))
        cuts = np.where(d > scene_cut_diff_threshold)[0] + 1
        summary["possible_cut_frames"] = [int(i) for i in cuts[:MAX_LISTED_EVENTS]]
        if len(cuts):
            issues.append(Issue(
                "POSSIBLE_SCENE_CUT", "warning",
                f"{len(cuts)} abrupt frame change(s) (mean diff > {scene_cut_diff_threshold}); possible cut, replay or "
                "window switch. Check the contact sheet around these frames.",
                {"frame_indices": [int(i) for i in cuts[:MAX_LISTED_EVENTS]], "count": int(len(cuts))}))
    if stats.dimension_mismatches:
        issues.append(Issue(
            "FRAME_SIZE_CHANGES", "error",
            f"{len(stats.dimension_mismatches)} decoded frame(s) differ in size from the header; pixel coordinates are not consistent.",
            {"frame_indices": stats.dimension_mismatches[:MAX_LISTED_EVENTS]}))
    return summary, issues
