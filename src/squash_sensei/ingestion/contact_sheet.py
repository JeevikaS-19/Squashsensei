"""Contact sheets for eyeballing camera angle, player visibility and ball visibility.

Purpose
    One image showing evenly spaced frames from a clip, each labelled with its
    original frame index and timestamp, so a human can judge the shot quickly.

Input
    ``VideoSource``, ``FrameTimestamps``, tile count / columns / tile width,
    and an optional frame window.

Output
    ``contact_sheet.png`` plus ``contact_sheet.json`` mapping every tile to its
    original frame index, timestamp and the display scale used.

Design choices
    * Tiles are downscaled for DISPLAY ONLY. The scale factor is printed on the
      sheet and stored in the JSON. Source frames and extracted frames are
      untouched. Ball visibility cannot be judged at the default 320 px tile
      width (the ball is a few pixels): raise ``tile_width`` or narrow the
      window, or look at the full-resolution extracted frames.
    * Frame choice is by index, evenly spaced, so the sheet is reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .timestamps import FrameTimestamps
from .video_loader import VideoSource

_PAD = 6
_LABEL_H = 22
_HEADER_H = 40


def evenly_spaced_indices(lo: int, hi: int, count: int) -> list[int]:
    """``count`` unique indices spread over ``[lo, hi)``. Pure function."""
    n = hi - lo
    if n <= 0 or count <= 0:
        return []
    if n <= count:
        return list(range(lo, hi))
    return sorted({lo + int(round(i * (n - 1) / (count - 1))) for i in range(count)}) if count > 1 else [lo]


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_contact_sheet(
    source: VideoSource,
    timestamps: FrameTimestamps,
    out_path: str | Path,
    title: str = "",
    tiles: int = 24,
    columns: int = 6,
    tile_width: int = 320,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> dict:
    out_path = Path(out_path)
    n = len(timestamps)
    lo = start_frame or 0
    hi = min(end_frame if end_frame is not None else n, n)
    indices = evenly_spaced_indices(lo, hi, tiles)
    frames = source.read_frames(indices)
    indices = [i for i in indices if i in frames]
    if not indices:
        raise ValueError("No frames available for the contact sheet.")

    src_w, src_h = source.header.width, source.header.height
    scale = tile_width / src_w
    tile_h = max(1, int(round(src_h * scale)))
    cols = max(1, min(columns, len(indices)))
    rows = -(-len(indices) // cols)
    cell_w, cell_h = tile_width + _PAD, tile_h + _LABEL_H + _PAD
    sheet = Image.new("RGB", (cols * cell_w + _PAD, _HEADER_H + rows * cell_h + _PAD), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    small, big = _font(13), _font(15)
    header = (f"{title}  |  source {src_w}x{src_h} px  |  tiles scaled x{scale:.3f} (display only)  |  "
              f"timestamps: {timestamps.source}")
    draw.text((_PAD, 10), header, fill=(235, 235, 235), font=big)

    tile_records = []
    for k, idx in enumerate(indices):
        r, c = divmod(k, cols)
        x0 = _PAD + c * cell_w
        y0 = _HEADER_H + r * cell_h
        tile = cv2.resize(frames[idx], (tile_width, tile_h), interpolation=cv2.INTER_AREA)
        sheet.paste(Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)), (x0, y0 + _LABEL_H))
        t = timestamps.time_of(idx)
        draw.text((x0, y0 + 3), f"frame {idx}   t={t:.3f}s", fill=(255, 220, 120), font=small)
        tile_records.append({"tile": k, "row": r, "col": c, "frame_index": idx, "timestamp_s": t})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    meta = {
        "image": out_path.name, "sheet_size_px": [sheet.width, sheet.height],
        "source_size_px": [src_w, src_h], "tile_size_px": [tile_width, tile_h],
        "display_scale": scale, "scaling_is_display_only": True,
        "timestamp_source": timestamps.source, "tiles": tile_records,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
