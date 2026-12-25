import csv

import cv2
import numpy as np
import pytest

from conftest import H, W, decode_index
from squash_sensei.ingestion.ffmpeg_tools import decode_timestamps, probe_stream
from squash_sensei.ingestion.frame_extractor import extract_frames, select_indices
from squash_sensei.ingestion.timestamps import FrameTimestamps
from squash_sensei.ingestion.video_loader import VideoSource


def _timeline(path):
    info = probe_stream(path)
    d = decode_timestamps(path, info.time_base_den)
    return FrameTimestamps.from_pts(d.pts, d.time_base)


def test_select_indices_stride_is_absolute():
    assert select_indices(50, None, every=10) == [0, 10, 20, 30, 40]
    assert select_indices(50, None, every=10, start_frame=5, end_frame=35) == [10, 20, 30]
    assert select_indices(50, None, every=1, max_frames=3) == [0, 1, 2]
    with pytest.raises(ValueError):
        select_indices(50, None, every=0)


def test_select_by_time(cfr_video, have_ffmpeg):
    if not have_ffmpeg:
        pytest.skip("ffmpeg required")
    ts = _timeline(cfr_video)
    idx = select_indices(len(ts), ts, every=1, start_s=1.0, end_s=1.2)
    assert idx == [30, 31, 32, 33, 34, 35]


def test_extracted_frames_keep_original_index_timestamp_and_pixels(cfr_video, tmp_path, have_ffmpeg):
    if not have_ffmpeg:
        pytest.skip("ffmpeg required")
    ts = _timeline(cfr_video)
    with VideoSource(cfr_video) as s:
        res = extract_frames(s, ts, tmp_path, select_indices(len(ts), ts, every=7))
        reference = dict(s.iter_frames())
    assert res.frame_indices == [0, 7, 14, 21, 28, 35, 42, 49, 56]
    rows = list(csv.DictReader(open(res.index_csv)))
    assert [int(r["frame_index"]) for r in rows] == res.frame_indices
    for r in rows:
        i = int(r["frame_index"])
        assert r["filename"] == f"frames/frame_{i:06d}.png"          # not renumbered
        assert float(r["timestamp_s"]) == pytest.approx(ts.time_of(i), abs=1e-9)
        assert int(r["pts"]) == int(ts.pts[i])
        img = cv2.imread(str(tmp_path / r["filename"]))
        assert img.shape == (H, W, 3) and (int(r["width"]), int(r["height"])) == (W, H)   # no resize
        assert decode_index(img) == i                                # content is the right frame
        assert np.array_equal(img, reference[i])                     # PNG is lossless vs decoded pixels


def test_indices_survive_a_timing_gap(vfr_video, tmp_path):
    ts = _timeline(vfr_video)
    with VideoSource(vfr_video) as s:
        res = extract_frames(s, ts, tmp_path, [19, 20, 21])
    rows = list(csv.DictReader(open(res.index_csv)))
    t = [float(r["timestamp_s"]) for r in rows]
    # frame 20 here is original frame 30: 10 frames (1/3 s) later than frame 19
    assert t[1] - t[0] == pytest.approx(11 / 30, abs=1e-3)
    assert t[2] - t[1] == pytest.approx(1 / 30, abs=1e-3)
    img = cv2.imread(str(tmp_path / rows[1]["filename"]))
    assert abs(decode_index(img) - 30) <= 0   # decoded index 20 shows original content frame 30


def test_jpg_option_and_bad_format(cfr_video, tmp_path, have_ffmpeg):
    if not have_ffmpeg:
        pytest.skip("ffmpeg required")
    ts = _timeline(cfr_video)
    with VideoSource(cfr_video) as s:
        res = extract_frames(s, ts, tmp_path, [3], image_format="jpg")
        assert (tmp_path / "frames" / "frame_000003.jpg").is_file()
        with pytest.raises(ValueError):
            extract_frames(s, ts, tmp_path, [3], image_format="bmp")
    assert res.frame_indices == [3]
