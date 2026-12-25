from fractions import Fraction

import numpy as np
import pytest

from squash_sensei.ingestion.ffmpeg_tools import (decode_timestamps, parse_showinfo, parse_stream_info,
                                                  probe_stream)
from squash_sensei.ingestion.timestamps import FrameTimestamps, analyze_timing

REAL_FFMPEG_I = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'x.mp4':
  Duration: 00:00:34.83, start: 0.000000, bitrate: 7339 kb/s
  Stream #0:0[0x1](und): Video: h264 (Main) (avc1 / 0x31637661), yuv420p(progressive), 1428x1172 [SAR 1:1 DAR 357:293], 7144 kb/s, 30 fps, 30 tbr, 30k tbn (default)
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 192 kb/s (default)
"""


def test_parse_stream_info_from_real_ffmpeg_text():
    s = parse_stream_info(REAL_FFMPEG_I)
    assert (s.width, s.height) == (1428, 1172)
    assert s.codec == "h264" and s.pix_fmt == "yuv420p"
    assert s.declared_fps == 30 and s.time_base_den == 30000
    assert s.sar == (1, 1) and s.interlaced is False
    assert s.audio_stream_count == 1 and s.container_duration_s == pytest.approx(34.83)


def test_parse_showinfo_uses_exact_integer_pts():
    text = "\n".join(
        f"[Parsed_showinfo_0 @ 0x1] n:{n:4d} pts:{p:7d} pts_time:{p/30000:g} duration: 1000" for n, p in enumerate([0, 1000, 2001, 3000]))
    dec = parse_showinfo(text, 30000)
    assert dec.pts == [0, 1000, 2001, 3000]
    assert dec.time_base == Fraction(1, 30000)
    assert dec.times_s()[2] == pytest.approx(2001 / 30000)


def _ts(times, tick=Fraction(1, 30000)):
    return FrameTimestamps.from_pts([int(round(t / float(tick))) for t in times], tick)


def test_constant_rate_is_constant():
    a = analyze_timing(_ts(np.arange(100) / 30.0), declared_fps=30.0)
    assert a.is_constant_rate and not a.issues
    assert a.mean_fps == pytest.approx(30.0)


def test_dropped_frames_flagged_as_gap_and_vfr():
    t = np.arange(100) / 30.0
    t = np.delete(t, range(40, 45))          # 5 frames dropped
    a = analyze_timing(_ts(t), declared_fps=30.0)
    assert a.is_constant_rate is False
    codes = {i.code for i in a.issues}
    assert "TIMING_GAPS" in codes and "VARIABLE_FRAME_RATE" in codes
    assert a.gap_frames == [40]              # first frame AFTER the gap, original index preserved


def test_non_monotonic_is_error():
    t = np.arange(10) / 30.0
    t[5] = t[4]
    a = analyze_timing(_ts(t))
    assert any(i.code == "NON_MONOTONIC_TIMESTAMPS" and i.severity == "error" for i in a.issues)


def test_true_variable_rate_not_confused_with_rounding():
    # 1 ms time base: 33/34 ms alternation is rounding jitter, not VFR
    t = [round(i * 1000 / 30) / 1000 for i in range(120)]
    a = analyze_timing(_ts(t, Fraction(1, 1000)), declared_fps=30.0)
    assert a.is_constant_rate


def test_fps_mismatch_reported():
    a = analyze_timing(_ts(np.arange(100) / 25.0), declared_fps=30.0)
    assert any(i.code == "FPS_MISMATCH" for i in a.issues)


def test_too_few_frames():
    a = analyze_timing(_ts([0.0]))
    assert a.issues[0].code == "TOO_FEW_FRAMES"


def test_fallback_source_is_flagged():
    ts = FrameTimestamps.from_seconds(np.arange(10) / 30.0, "opencv_pos_msec")
    assert any(i.code == "TIMESTAMP_SOURCE_FALLBACK" for i in analyze_timing(ts).issues)


def test_csv_has_every_frame(tmp_path):
    ts = _ts(np.arange(7) / 30.0)
    p = tmp_path / "t.csv"
    ts.write_csv(p)
    rows = p.read_text().strip().splitlines()
    assert rows[0] == "frame_index,pts,timestamp_s,delta_s" and len(rows) == 8


def test_ffmpeg_timeline_matches_cfr_video(cfr_video, have_ffmpeg):
    if not have_ffmpeg:
        pytest.skip("ffmpeg required")
    info = probe_stream(cfr_video)
    dec = decode_timestamps(cfr_video, info.time_base_den)
    assert len(dec.pts) == 60
    a = analyze_timing(FrameTimestamps.from_pts(dec.pts, dec.time_base), declared_fps=info.declared_fps)
    assert a.is_constant_rate and a.mean_fps == pytest.approx(30.0, rel=1e-3)


def test_ffmpeg_timeline_detects_real_gap(vfr_video):
    info = probe_stream(vfr_video)
    dec = decode_timestamps(vfr_video, info.time_base_den)
    assert len(dec.pts) == 50
    a = analyze_timing(FrameTimestamps.from_pts(dec.pts, dec.time_base))
    assert a.is_constant_rate is False
    assert a.gap_frames == [20]              # 20 frames before the gap -> next decoded index is 20
