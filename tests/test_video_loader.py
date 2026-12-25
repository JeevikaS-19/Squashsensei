import pytest

from conftest import H, W, decode_index
from squash_sensei.ingestion.video_loader import VideoLoadError, VideoSource


def test_opens_and_reports_header(cfr_video):
    with VideoSource(cfr_video) as s:
        assert (s.header.width, s.header.height) == (W, H)
        assert s.header.declared_fps == pytest.approx(30.0)
        assert s.header.declared_frame_count == 60


def test_frames_keep_original_size_and_order(cfr_video):
    with VideoSource(cfr_video) as s:
        frames = list(s.iter_frames())
    assert len(frames) == 60
    assert all(f.shape == (H, W, 3) for _, f in frames)           # never resized
    assert [i for i, _ in frames] == list(range(60))
    assert all(decode_index(f) == i for i, f in frames)           # index really matches content


def test_window_keeps_absolute_indices(cfr_video):
    with VideoSource(cfr_video) as s:
        got = list(s.iter_frames(start=10, stop=14))
    assert [i for i, _ in got] == [10, 11, 12, 13]
    assert [decode_index(f) for _, f in got] == [10, 11, 12, 13]


def test_read_frames_selected(cfr_video):
    with VideoSource(cfr_video) as s:
        got = s.read_frames([5, 40, 5])
    assert sorted(got) == [5, 40]
    assert decode_index(got[40]) == 40


def test_missing_file(tmp_path):
    with pytest.raises(VideoLoadError, match="not found"):
        VideoSource(tmp_path / "nope.mp4")


def test_corrupt_file(corrupt_video):
    with pytest.raises(VideoLoadError):
        VideoSource(corrupt_video)


def test_empty_file(tmp_path):
    p = tmp_path / "empty.mp4"
    p.write_bytes(b"")
    with pytest.raises(VideoLoadError, match="empty"):
        VideoSource(p)
