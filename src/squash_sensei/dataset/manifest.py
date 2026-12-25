"""Clip manifest: one JSON record per source clip.

Purpose
    The dataset's index of clips. Records where a clip came from, what the file
    is, how the camera was placed, what kind of clip it is, and what we are
    allowed to do with it. Later stages (pose, ball labels, splits) refer to
    clips by ``clip_id`` only.

Input
    The metadata report (machine-measured facts) plus human-supplied fields
    (source URL, camera position, clip type, usage restrictions).

Output
    ``data/manifest/clips/<clip_id>.json`` (hand-editable, diff-friendly) and an
    optional combined ``clips.jsonl`` export.

Design choices
    * Two kinds of fields. MEASURED fields (file hash, resolution, fps, issues)
      are overwritten on every ingest. HUMAN fields (url, camera, type, usage)
      are only changed when the caller supplies a value, so re-running ingest
      never erases manual entries.
    * Unknown is explicit (``"unknown"`` / ``null``) and listed in
      ``review.needs_review``. We never guess a source URL or a licence.
    * Usage defaults are conservative, following the plan: research use only,
      do not republish frames without permission.
    * ``split`` lives at CLIP level: train/val/test are never mixed inside one
      video (engineering rule 3).
    * Coordinates anywhere downstream refer to the original pixel grid recorded
      under ``video.width/height``.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1.0"

CAMERA_POSITIONS = ("high_back", "low_back", "side", "front", "overhead",
                    "floor_phone_behind_glass", "broadcast_mixed", "other", "unknown")
CLIP_TYPES = ("solo_drill", "pro_match", "amateur_match", "other", "unknown")
ACQUISITION_METHODS = ("youtube_download", "screen_recording", "own_recording", "other", "unknown")
PERMISSION_STATUS = ("unknown", "own_footage", "permission_granted", "research_only_no_redistribution", "restricted")
SPLITS = ("unassigned", "train", "val", "test")

# Fields a human fills in. Used by the merge so re-ingesting never wipes them.
HUMAN_SECTIONS = ("source", "camera", "clip", "usage", "split")


def empty_human_fields() -> dict:
    return {
        "source": {
            "url": None, "title": None, "channel": None,
            "acquisition_method": "unknown",       # how the file in v1_clips was obtained
            "accessed_date": None,                 # YYYY-MM-DD
            "original_time_range": None,           # e.g. "12:03-12:31" in the source video
            "notes": None,
        },
        "camera": {
            "position": "unknown", "fixed": None,
            "height_and_distance_notes": None, "notes": None,
        },
        "clip": {
            "type": "unknown", "num_players": None,
            "trimmed_no_cuts_or_replays": None,
            "court_colour": None, "ball_colour": None, "notes": None,
        },
        "usage": {
            "permission_status": "unknown",
            "research_use_only": True,
            "may_redistribute_video": False,
            "may_redistribute_frames": False,
            "restrictions": None,
        },
        "split": "unassigned",
    }


def build_entry(report: dict, artifacts: dict, project_root: Path, video_path: Path,
                human: dict | None = None) -> dict:
    """Assemble a manifest entry from a metadata report. ``human`` overrides default human fields."""
    entry = {"schema_version": SCHEMA_VERSION, "clip_id": report["clip_id"]}
    try:
        rel = video_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        rel = str(video_path.resolve())
    entry["file"] = {"path": rel, **{k: report["file"][k] for k in ("name", "size_bytes", "sha256")}}
    v, t = report["video"], report["timing"]
    entry["video"] = {
        "width": v["width"], "height": v["height"], "coordinate_reference": v["coordinate_reference"],
        "codec": v["codec"], "pix_fmt": v["pix_fmt"], "sar": v["sar"], "rotation_deg": v["rotation_deg"],
        "frame_count": t["frame_count"], "duration_s": t["duration_s"],
        "declared_fps": t["declared_fps_container"] or t["declared_fps_opencv"],
        "measured_mean_fps": t["measured_mean_fps"],
        "is_constant_frame_rate": t["is_constant_frame_rate"],
        "timestamp_source": t["timestamp_source"], "time_base": t["time_base"],
        "has_audio": v["has_audio"],
    }
    human_defaults = empty_human_fields()
    for sec in HUMAN_SECTIONS:
        entry[sec] = deepcopy(human_defaults[sec])
    if human:
        apply_human(entry, human)
    entry["ingestion"] = {
        "generated_at": report["generated_at"],
        "tools": report["tools"],
        "artifacts": artifacts,
        "issue_counts": report["issue_counts"],
        "issue_codes": sorted({i["code"] for i in report["issues"]}),
    }
    entry["review"] = {"needs_review": compute_needs_review(entry)}
    return entry


def apply_human(entry: dict, human: dict) -> None:
    """Overlay human-supplied values (only keys whose value is not None)."""
    for sec, val in human.items():
        if sec == "split":
            if val is not None:
                entry["split"] = val
        elif sec in HUMAN_SECTIONS and isinstance(val, dict):
            for k, x in val.items():
                if x is not None:
                    entry[sec][k] = x


def merge_with_existing(new: dict, existing: dict | None) -> dict:
    """Keep previously entered human fields; refresh measured fields."""
    if not existing:
        return new
    merged = deepcopy(new)
    for sec in HUMAN_SECTIONS:
        if sec == "split":
            if existing.get("split", "unassigned") != "unassigned" and new["split"] == "unassigned":
                merged["split"] = existing["split"]
            continue
        for k, old in existing.get(sec, {}).items():
            default = empty_human_fields()[sec].get(k)
            if k in merged[sec] and merged[sec][k] == default and old != default:
                merged[sec][k] = old
    merged["review"] = {"needs_review": compute_needs_review(merged)}
    return merged


def compute_needs_review(entry: dict) -> list[str]:
    todo = []
    if not entry["source"]["url"]:
        todo.append("source.url")
    if entry["source"]["acquisition_method"] == "unknown":
        todo.append("source.acquisition_method")
    if entry["camera"]["position"] == "unknown":
        todo.append("camera.position")
    if entry["clip"]["type"] == "unknown":
        todo.append("clip.type")
    if entry["usage"]["permission_status"] == "unknown":
        todo.append("usage.permission_status")
    return todo


def validate_entry(entry: dict) -> list[str]:
    """Return a list of problems (empty = valid)."""
    errs: list[str] = []

    def need(d: dict, key: str, where: str) -> bool:
        if key not in d:
            errs.append(f"missing {where}.{key}")
            return False
        return True

    for k in ("schema_version", "clip_id", "file", "video", "source", "camera", "clip", "usage", "split", "ingestion", "review"):
        need(entry, k, "entry")
    if errs:
        return errs
    if entry["schema_version"] != SCHEMA_VERSION:
        errs.append(f"unsupported schema_version {entry['schema_version']!r}")
    if not entry["clip_id"] or not all(c.isalnum() or c in "-_." for c in entry["clip_id"]):
        errs.append("clip_id must be non-empty and contain only letters, digits, '-', '_' or '.'")
    for key in ("width", "height", "frame_count"):
        if not isinstance(entry["video"].get(key), int) or entry["video"][key] <= 0:
            errs.append(f"video.{key} must be a positive integer")
    if len(entry["file"].get("sha256", "")) != 64:
        errs.append("file.sha256 must be a 64-character hex digest")
    choices = [
        ("source.acquisition_method", entry["source"].get("acquisition_method"), ACQUISITION_METHODS),
        ("camera.position", entry["camera"].get("position"), CAMERA_POSITIONS),
        ("clip.type", entry["clip"].get("type"), CLIP_TYPES),
        ("usage.permission_status", entry["usage"].get("permission_status"), PERMISSION_STATUS),
        ("split", entry["split"], SPLITS),
    ]
    for name, val, allowed in choices:
        if val not in allowed:
            errs.append(f"{name}={val!r} not in {allowed}")
    if entry["usage"].get("may_redistribute_frames") and entry["usage"].get("permission_status") in ("unknown", "restricted"):
        errs.append("usage.may_redistribute_frames is true but permission_status is unknown/restricted")
    return errs


def manifest_path(manifest_dir: str | Path, clip_id: str) -> Path:
    return Path(manifest_dir) / f"{clip_id}.json"


def load_entry(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_entry(entry: dict, manifest_dir: str | Path) -> Path:
    """Validate, merge with any existing human fields, and write. Returns the file path."""
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_path(manifest_dir, entry["clip_id"])
    existing = load_entry(path) if path.is_file() else None
    merged = merge_with_existing(entry, existing)
    errs = validate_entry(merged)
    if errs:
        raise ValueError("Invalid manifest entry: " + "; ".join(errs))
    path.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def export_jsonl(manifest_dir: str | Path, out_path: str | Path) -> int:
    files = sorted(Path(manifest_dir).glob("*.json"))
    with open(out_path, "w", encoding="utf-8") as f:
        for p in files:
            f.write(json.dumps(load_entry(p), ensure_ascii=False) + "\n")
    return len(files)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
