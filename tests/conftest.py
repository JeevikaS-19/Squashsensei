"""Synthetic test videos. Each frame encodes its own index as 12 black/white blocks,
so tests can prove which source frame an extracted image really is, even after lossy encoding."""

import shutil
import subprocess

import cv2
import numpy as np
import pytest

BITS = 12
BLOCK = 24
W, H = 320, 240


def make_frame(index: int) -> np.ndarray:
    img = np.full((H, W, 3), 90, np.uint8)
    for b in range(BITS):
        v = 255 if (index >> b) & 1 else 0
        img[10:10 + BLOCK, 10 + b * (BLOCK + 2): 10 + b * (BLOCK + 2) + BLOCK] = v
    cv2.circle(img, (40 + (index * 3) % 200, 150), 18, (0, 200, 255), -1)  # moving content
    return img


def decode_index(img: np.ndarray) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    val = 0
    for b in range(BITS):
        x = 10 + b * (BLOCK + 2) + BLOCK // 2
        if gray[10 + BLOCK // 2, x] > 150:
            val |= 1 << b
    return val


@pytest.fixture(scope="session")
def have_ffmpeg():
    return shutil.which("ffmpeg") is not None


@pytest.fixture(scope="session")
def cfr_video(tmp_path_factory):
    """60 frames, 30 fps, constant rate."""
    p = tmp_path_factory.mktemp("vid") / "cfr.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    for i in range(60):
        w.write(make_frame(i))
    w.release()
    return p


@pytest.fixture(scope="session")
def vfr_video(tmp_path_factory, cfr_video, have_ffmpeg):
    """Same content with frames 20-29 removed but timestamps kept -> a 10-frame timing gap."""
    if not have_ffmpeg:
        pytest.skip("ffmpeg required")
    p = tmp_path_factory.mktemp("vid") / "vfr.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(cfr_video),
         "-vf", "select='not(between(n,20,29))'", "-fps_mode", "passthrough", "-c:v", "libx264",
         "-crf", "10", "-video_track_timescale", "30000", str(p)],
        check=True)
    return p


@pytest.fixture()
def corrupt_video(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"this is not a video" * 100)
    return p
