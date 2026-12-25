"""Video loading with OpenCV.

Purpose
    Open a video, expose its header properties, and decode frames sequentially
    in their ORIGINAL pixel dimensions with their ORIGINAL frame indices.

Input
    Path to an MP4/MOV/etc. file.

Output
    ``VideoSource`` with ``iter_frames()`` yielding ``(frame_index, BGR ndarray)``.

Design choices
    * Sequential decoding only. Seeking with ``CAP_PROP_POS_FRAMES`` is not
      frame-accurate on H.264 and would silently shift indices.
    * Frames are never resized, cropped or colour-converted here.
    * OpenCV's automatic rotation (``CAP_PROP_ORIENTATION_AUTO``) is switched
      OFF so frames keep the stored pixel layout, which is the project's
      reference coordinate system. A rotation tag in the file is reported as an
      issue instead of being applied silently.
    * Header properties (frame count, fps) from OpenCV are hints only; the
      authoritative timeline is built in ``timestamps.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


class VideoLoadError(RuntimeError):
    """The file is missing, unreadable, or contains no decodable video."""


@dataclass
class OpenCVHeader:
    width: int
    height: int
    declared_fps: float
    declared_frame_count: int
    orientation_meta_deg: float | None
    fourcc: str


class VideoSource:
    """Thin, deterministic wrapper around ``cv2.VideoCapture``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise VideoLoadError(f"Video file not found: {self.path}")
        if self.path.stat().st_size == 0:
            raise VideoLoadError(f"Video file is empty: {self.path}")

        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise VideoLoadError(f"OpenCV could not open (unsupported or corrupt): {self.path}")
        # Keep stored pixel layout; do not auto-rotate. Property may be unsupported on old builds.
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        self._cap = cap

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            self.close()
            raise VideoLoadError(f"Video reports invalid size {w}x{h}: {self.path}")
        orient = cap.get(cv2.CAP_PROP_ORIENTATION_META)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
        self.header = OpenCVHeader(
            width=w, height=h,
            declared_fps=float(cap.get(cv2.CAP_PROP_FPS)),
            declared_frame_count=int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
            orientation_meta_deg=float(orient) if orient else None,
            fourcc=fourcc,
        )

    # -- context manager -------------------------------------------------
    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_cap", None) is not None:
            self._cap.release()
            self._cap = None

    # -- decoding --------------------------------------------------------
    def iter_frames(self, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(original_frame_index, frame)`` for ``start <= index < stop``.

        Decodes from the beginning each call (frames before ``start`` are
        decoded and discarded) so the index is always exact. A fresh capture is
        opened per call, so calls are independent.
        """
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise VideoLoadError(f"OpenCV could not re-open: {self.path}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        try:
            index = 0
            while stop is None or index < stop:
                ok, frame = cap.read()
                if not ok:
                    break
                if index >= start:
                    yield index, frame
                index += 1
        finally:
            cap.release()

    def read_frames(self, indices: list[int]) -> dict[int, np.ndarray]:
        """Decode only the requested original indices in one sequential pass."""
        wanted = sorted(set(int(i) for i in indices))
        if not wanted:
            return {}
        out: dict[int, np.ndarray] = {}
        remaining = set(wanted)
        for idx, frame in self.iter_frames(0, wanted[-1] + 1):
            if idx in remaining:
                out[idx] = frame
                remaining.discard(idx)
        return out
