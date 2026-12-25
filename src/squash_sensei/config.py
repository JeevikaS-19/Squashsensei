"""Load ``configs/video.yaml`` over built-in defaults.

Purpose: keep every tolerance and default in one documented place.
Input: optional YAML path. Output: a nested dict with all keys present.
Design choice: defaults live here too, so the code works without the file.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "frames": {"every": 10, "format": "png", "jpg_quality": 95},
    "contact_sheet": {"tiles": 24, "columns": 6, "tile_width": 320},
    "timing": {"vfr_tolerance": 0.05, "gap_factor": 1.5, "burst_factor": 0.5, "fps_mismatch_tolerance": 0.01},
    "quality": {
        "duplicate_diff_threshold": 0.02, "duplicate_ratio_warn": 0.05,
        "scene_cut_diff_threshold": 20.0, "analysis_width": 160,
    },
    "expectations": {"min_duration_s": 10, "max_duration_s": 30, "min_short_side_px": 720, "low_fps_threshold": 50},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict:
    if path is None:
        default = Path(__file__).resolve().parents[2] / "configs" / "video.yaml"
        path = default if default.is_file() else None
    if path is None:
        return copy.deepcopy(DEFAULTS)
    with open(path, "r", encoding="utf-8") as f:
        return _merge(DEFAULTS, yaml.safe_load(f) or {})
