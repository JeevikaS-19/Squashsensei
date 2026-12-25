"""Command line: ``python -m squash_sensei <command>``.

Commands
    ingest              metadata report + frames + contact sheet + manifest entry for one video
    validate-manifest   check every manifest entry
    validate-annotations  check an annotation file against its clip's timeline and manifest
    export-manifest     write all manifest entries to one JSONL file
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .annotations.schema import validate_annotations
from .config import load_config
from .dataset import manifest as mf
from .ingestion.ffmpeg_tools import FFmpegError
from .ingestion.video_loader import VideoLoadError
from .pipeline import ingest_video


def _human_from_args(a) -> dict:
    return {
        "source": {"url": a.source_url, "title": a.title, "channel": a.channel,
                   "acquisition_method": a.acquisition, "accessed_date": a.accessed_date,
                   "original_time_range": a.original_time_range, "notes": a.source_notes},
        "camera": {"position": a.camera_position, "fixed": a.camera_fixed, "notes": a.camera_notes},
        "clip": {"type": a.clip_type, "num_players": a.num_players, "court_colour": a.court_colour,
                 "ball_colour": a.ball_colour, "trimmed_no_cuts_or_replays": a.trimmed, "notes": a.clip_notes},
        "usage": {"permission_status": a.permission, "restrictions": a.restrictions},
        "split": a.split,
    }


def cmd_ingest(a) -> int:
    cfg = load_config(a.config)
    try:
        res = ingest_video(
            a.video, out_root=a.out, clip_id=a.clip_id, config=cfg, human=_human_from_args(a),
            manifest_dir=None if a.no_manifest else a.manifest_dir, project_root=a.project_root,
            every=a.every, image_format=a.format, start_s=a.start, end_s=a.end, max_frames=a.max_frames,
            skip_frames=a.no_frames, sheet_tiles=a.sheet_tiles, sheet_columns=a.sheet_columns,
            sheet_tile_width=a.sheet_tile_width)
    except (VideoLoadError, FFmpegError, OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    r = res.report
    t = r["timing"]
    print(f"\n=== {res.clip_id} ===")
    print(f"{r['video']['width']}x{r['video']['height']}  {t['frame_count']} frames  {t['duration_s']:.2f}s  "
          f"mean {t['measured_mean_fps']:.3f} fps  constant-rate={t['is_constant_frame_rate']}  "
          f"timestamps={t['timestamp_source']}")
    c = r["issue_counts"]
    print(f"Issues: {c['error']} error, {c['warning']} warning, {c['info']} info")
    for i in r["issues"]:
        print(f"  [{i['severity']:7}] {i['code']}: {i['message']}")
    print(f"Frames written: {res.frames_written}")
    print(f"Output dir:     {res.out_dir}")
    print(f"Contact sheet:  {res.contact_sheet}")
    if res.manifest_path:
        entry = mf.load_entry(res.manifest_path)
        print(f"Manifest entry: {res.manifest_path}")
        if entry["review"]["needs_review"]:
            print(f"  still to fill in by hand: {', '.join(entry['review']['needs_review'])}")
    return 1 if c["error"] else 0


def cmd_validate_manifest(a) -> int:
    bad = 0
    files = sorted(Path(a.manifest_dir).glob("*.json"))
    for p in files:
        errs = mf.validate_entry(mf.load_entry(p))
        print(f"{'OK  ' if not errs else 'FAIL'} {p.name}")
        for e in errs:
            print(f"     - {e}")
        bad += bool(errs)
    print(f"{len(files)} entries, {bad} invalid")
    return 1 if bad else 0


def cmd_export_manifest(a) -> int:
    n = mf.export_jsonl(a.manifest_dir, a.out)
    print(f"Wrote {n} entries to {a.out}")
    return 0


def cmd_validate_annotations(a) -> int:
    data = json.loads(Path(a.file).read_text(encoding="utf-8"))
    times = None
    tpath = Path(a.out) / data.get("clip_id", "") / "timestamps.csv"
    if tpath.is_file():
        with open(tpath) as f:
            times = [float(r["timestamp_s"]) for r in csv.DictReader(f)]
    entry = None
    mpath = mf.manifest_path(a.manifest_dir, data.get("clip_id", ""))
    if mpath.is_file():
        entry = mf.load_entry(mpath)
    errs = validate_annotations(data, times, entry)
    print(f"timeline cross-check: {'yes' if times else 'NO (timestamps.csv not found)'}; "
          f"manifest cross-check: {'yes' if entry else 'NO (manifest entry not found)'}")
    for e in errs:
        print(f"  - {e}")
    print("valid" if not errs else f"{len(errs)} problem(s)")
    return 1 if errs else 0


def _timeline(out, clip_id):
    with open(Path(out) / clip_id / "timestamps.csv") as f:
        return [float(r["timestamp_s"]) for r in csv.DictReader(f)]


def cmd_list_overlaps(a) -> int:
    import pandas as pd
    from .tracking import overlaps as ov
    d = Path(a.out) / a.clip_id
    times = _timeline(a.out, a.clip_id)
    det = pd.read_csv(d / "players" / "person_detections.csv")
    n, o = ov.per_frame_state(det, len(times), a.min_height)
    segs = ov.find_segments(n, o, times, a.iomin, a.merge_gap)
    ov.write_csv(segs, d / "players" / "overlaps.csv")
    print(f"{len(segs)} overlap segment(s) in {a.clip_id}  (min_height={a.min_height}px, iomin>={a.iomin}, merge_gap={a.merge_gap})")
    print(f"{'id':>3} {'start':>6} {'end':>6} {'frames':>6} {'start_s':>8} {'end_s':>8} {'dur_s':>6}  cause")
    for s in segs:
        print(f"{s.segment_id:>3} {s.start_frame:>6} {s.end_frame:>6} {s.n_frames:>6} {s.start_s:>8.2f} {s.end_s:>8.2f} {s.duration_s:>6.2f}  {s.cause}")
    print(f"total frames in overlap: {sum(s.n_frames for s in segs)} of {len(times)}")
    return 0


def cmd_label_identity(a) -> int:
    from .labeling.identity_tool import run
    d = Path(a.out) / a.clip_id
    run(a.video, a.clip_id, d / "timestamps.csv", a.labels or f"data/annotations/{a.clip_id}.identity_labels.json",
        d / "label_cache", d / "players" / "overlaps.csv", a.margin, a.a, a.b, d / "players" / "person_detections.csv")
    return 0


def cmd_validate_identity(a) -> int:
    from .labeling import identity_labels as L
    data = L.load(a.file)
    errs = L.validate(data, _timeline(a.out, data["clip_id"]))
    print(f"{len(data['frames'])} labelled frames, {len(data['hits'])} hits")
    for e in errs:
        print("  -", e)
    print("valid" if not errs else f"{len(errs)} problem(s)")
    return 1 if errs else 0


def cmd_label_walls(a) -> int:
    from .labeling.wall_tool import run
    d = Path(a.out) / a.clip_id
    res = run(a.video, a.clip_id, a.frame, a.clicks or f"data/annotations/{a.clip_id}.wall_clicks.json", d / "court" / "court_calibration.json", d / "court")
    if res: print_walls(res)
    return 0


def print_walls(res) -> None:
    print("camera fit:", res["fit_reprojection_px"], "| anchor:", res["anchor"]["assumed"])
    for k, v in res["lines"].items():
        if "height_m" in v: print(f"  {k:14s} height {v['height_m']:.3f} m (+-{v.get('spread_m', 0):.3f}, n={v.get('n', '-')})  regulation {v.get('regulation_m', '-')}  [{v['status']}]")
        elif "z_at_front_m" in v: print(f"  {k:14s} z at front {v['z_at_front_m']:.2f} m -> back {v['z_at_back_m']:.2f} m over visible y {v['visible_y_range_m'][0]:.1f}-{v['visible_y_range_m'][1]:.1f} m  [{v['status']}]")
    if "cross_check" in res: print("cross-check:", res["cross_check"])


def cmd_compute_walls(a) -> int:
    import json as _j, cv2
    from .labeling import wall_tool as wt
    from .calibration import walls as Wl
    d = Path(a.out) / a.clip_id; data = _j.loads(Path(a.clicks or f"data/annotations/{a.clip_id}.wall_clicks.json").read_text())
    res = wt.compute(data, d / "court" / "court_calibration.json"); Wl.save(res, d / "court" / "court_walls.json"); print_walls(res)
    from .ingestion.video_loader import VideoSource
    with VideoSource(a.video) as s: fr = next(f for i, f in s.iter_frames(data["frame_index"], data["frame_index"] + 1))
    cv2.imwrite(str(d / "court" / "court_walls_overlay.png"), Wl.draw(fr, res, wt.clicks_of(data))); print("overlay:", d / "court" / "court_walls_overlay.png")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="squash_sensei", description="Squash Sensei Phase 1 video ingestion")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("ingest", help="process one video")
    i.add_argument("video")
    i.add_argument("--out", default="outputs", help="output root (default: outputs)")
    i.add_argument("--clip-id")
    i.add_argument("--config")
    i.add_argument("--manifest-dir", default="data/manifest/clips")
    i.add_argument("--project-root", default=".")
    i.add_argument("--no-manifest", action="store_true")
    g = i.add_argument_group("frame extraction")
    g.add_argument("--every", type=int, help="keep every Nth ORIGINAL frame index (1 = all). Default from config (10).")
    g.add_argument("--format", choices=["png", "jpg"], help="png is lossless (default); jpg is lossy")
    g.add_argument("--start", type=float, help="start time in seconds (inclusive)")
    g.add_argument("--end", type=float, help="end time in seconds (exclusive)")
    g.add_argument("--max-frames", type=int)
    g.add_argument("--no-frames", action="store_true", help="skip frame extraction")
    g = i.add_argument_group("contact sheet")
    g.add_argument("--sheet-tiles", type=int)
    g.add_argument("--sheet-columns", type=int)
    g.add_argument("--sheet-tile-width", type=int, help="display width per tile in px (default 320)")
    g = i.add_argument_group("manifest fields (human-entered; left unchanged if omitted)")
    g.add_argument("--source-url")
    g.add_argument("--title")
    g.add_argument("--channel")
    g.add_argument("--acquisition", choices=mf.ACQUISITION_METHODS)
    g.add_argument("--accessed-date", help="YYYY-MM-DD")
    g.add_argument("--original-time-range", help="e.g. 12:03-12:31 within the source video")
    g.add_argument("--source-notes")
    g.add_argument("--camera-position", choices=mf.CAMERA_POSITIONS)
    g.add_argument("--camera-fixed", type=lambda s: s.lower() in ("1", "true", "yes"))
    g.add_argument("--camera-notes")
    g.add_argument("--clip-type", choices=mf.CLIP_TYPES)
    g.add_argument("--num-players", type=int)
    g.add_argument("--court-colour")
    g.add_argument("--ball-colour")
    g.add_argument("--trimmed", type=lambda s: s.lower() in ("1", "true", "yes"), help="true if no cuts or replays")
    g.add_argument("--clip-notes")
    g.add_argument("--permission", choices=mf.PERMISSION_STATUS)
    g.add_argument("--restrictions", help="free-text usage restrictions")
    g.add_argument("--split", choices=mf.SPLITS)
    i.set_defaults(fn=cmd_ingest)

    v = sub.add_parser("validate-manifest")
    v.add_argument("--manifest-dir", default="data/manifest/clips")
    v.set_defaults(fn=cmd_validate_manifest)

    e = sub.add_parser("export-manifest")
    e.add_argument("--manifest-dir", default="data/manifest/clips")
    e.add_argument("--out", default="data/manifest/clips.jsonl")
    e.set_defaults(fn=cmd_export_manifest)

    va = sub.add_parser("validate-annotations")
    va.add_argument("file")
    va.add_argument("--out", default="outputs")
    va.add_argument("--manifest-dir", default="data/manifest/clips")
    va.set_defaults(fn=cmd_validate_annotations)
    lo = sub.add_parser("list-overlaps", help="list where the two players overlap or one box is lost (clip must have person_detections.csv)")
    lo.add_argument("clip_id"); lo.add_argument("--out", default="outputs")
    lo.add_argument("--min-height", type=float, default=200.0, help="provisional player filter: box height in px")
    lo.add_argument("--iomin", type=float, default=0.10, help="overlap = intersection / smaller box area")
    lo.add_argument("--merge-gap", type=int, default=5)
    lo.set_defaults(fn=cmd_list_overlaps)

    li = sub.add_parser("label-identity", help="open the A/B + hit labelling window")
    li.add_argument("video"); li.add_argument("--clip-id", required=True); li.add_argument("--out", default="outputs")
    li.add_argument("--labels"); li.add_argument("--margin", type=int, default=15)
    li.add_argument("--a", default="player A"); li.add_argument("--b", default="player B")
    li.set_defaults(fn=cmd_label_identity)

    lw = sub.add_parser("label-walls", help="click points on the wall lines (out lines, service line, tin)")
    lw.add_argument("video"); lw.add_argument("--clip-id", required=True); lw.add_argument("--frame", type=int, default=0)
    lw.add_argument("--out", default="outputs"); lw.add_argument("--clicks")
    lw.set_defaults(fn=cmd_label_walls)

    cw = sub.add_parser("compute-walls", help="compute and draw wall lines from saved clicks")
    cw.add_argument("video"); cw.add_argument("--clip-id", required=True); cw.add_argument("--out", default="outputs"); cw.add_argument("--clicks")
    cw.set_defaults(fn=cmd_compute_walls)

    vi = sub.add_parser("validate-identity-labels")
    vi.add_argument("file"); vi.add_argument("--out", default="outputs")
    vi.set_defaults(fn=cmd_validate_identity)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
