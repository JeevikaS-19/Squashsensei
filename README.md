# Squash Sensei

Phase 1: video ingestion, inspection and dataset preparation. Scope and plan: `claude_docs/`.
Status: `PROJECT_STATUS.md`. Decisions: `DECISIONS.md`. Data description: `DATASET_CARD.md`.

## Setup

```powershell
pip install -e .[dev]        # or: pip install -r requirements.txt && pip install -e . --no-deps
ffmpeg -version              # FFmpeg must be on PATH (or set SQUASH_FFMPEG to the exe)
python -m pytest -q          # 36 tests, ~30 s
```

## Process one clip

```powershell
python -m squash_sensei ingest "v1_clips\my_clip.mp4" --every 30 `
    --source-url "https://www.youtube.com/watch?v=..." --acquisition screen_recording `
    --camera-position high_back --clip-type pro_match --permission research_only_no_redistribution
```

Output in `outputs/<clip_id>/` and a manifest entry in `data/manifest/clips/<clip_id>.json`:

| File | What it is |
| --- | --- |
| `metadata_report.md` / `.json` | Resolution, fps, frame count, duration, timing stats and the issue list |
| `timestamps.csv` | `frame_index, pts, timestamp_s, delta_s` for EVERY frame |
| `frame_stats.csv` | Per frame: change from previous frame, sharpness, brightness |
| `frames/frame_<index>.png` + `frames_index.csv` | Extracted frames, named by ORIGINAL frame index |
| `contact_sheet.png` / `.json` | 24 labelled tiles; JSON maps tile to frame index and time |

Useful flags: `--every 1` (all frames; ~1000 PNGs per clip, several GB), `--start 5 --end 12` (seconds),
`--no-frames`, `--sheet-tile-width 640 --sheet-tiles 12` (bigger tiles to look for the ball),
`--format jpg` (lossy). Re-running keeps any manifest fields you filled in.

Other commands: `validate-manifest`, `export-manifest`, `validate-annotations <file>`.

## Layout

```
configs/video.yaml                tolerances and defaults (all documented)
src/squash_sensei/
  ingestion/  ffmpeg_tools  video_loader  timestamps  quality  frame_extractor  contact_sheet  metadata_report
  dataset/manifest.py             clip manifest schema, merge, validation
  annotations/schema.py           manual pose/ball label format + validator (format: docs/ANNOTATION_FORMAT.md)
  pipeline.py  cli.py             orchestration and command line
data/manifest/clips/              one JSON per clip
data/annotations/                 (empty) future label files
tests/                            synthetic videos whose frames encode their own index
```

Each module's docstring states purpose, input, output and design choices.
Large data (`v1_clips/`, `outputs/`) is git-ignored, per the architecture doc.
