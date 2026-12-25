import numpy as np
import pandas as pd
import pytest

from squash_sensei.calibration import court
from squash_sensei.labeling import identity_labels as L
from squash_sensei.labeling.identity_tool import render, read_windows
from squash_sensei.tracking.overlaps import find_segments, iomin, per_frame_state


def _det(rows):  # frame, x1,y1,x2,y2, conf
    return pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "confidence"])


def test_iomin():
    assert iomin([0, 0, 10, 10], [20, 0, 30, 10]) == 0
    assert iomin([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(0.5)
    assert iomin([0, 0, 100, 100], [10, 10, 20, 20]) == pytest.approx(1.0)   # small box inside big one


def _scenario():
    rows = []
    for f in range(40):
        rows += [[f, 100, 100, 200, 400, .9], [f, 500, 100, 600, 400, .9], [f, 10, 10, 40, 60, .9]]   # 2 players + a tiny spectator
    rows = [r for r in rows if not (10 <= r[0] <= 14 and r[1] == 500)]                  # player B lost frames 10-14
    rows = [r for r in rows if not (r[0] in (30, 31))] + []                              # nobody at all on 30,31 ...
    for f in (20, 21, 22):                                                               # boxes touching
        rows = [r for r in rows if not (r[0] == f and r[1] == 500)] + [[f, 150, 100, 250, 400, .9]]
    return _det(rows)


def test_overlap_segments_with_known_answer():
    n, ov = per_frame_state(_scenario(), 40, 200)
    segs = find_segments(n, ov, np.arange(40) / 30.0, 0.10, merge_gap=3)
    assert [(s.start_frame, s.end_frame, s.cause) for s in segs] == [
        (10, 14, "player_lost"), (20, 22, "boxes_overlap"), (30, 31, "player_lost")]
    assert segs[0].duration_s == pytest.approx(5 / 30)        # 5 frames at 30 fps, not 4/30
    assert segs[1].peak_overlap > 0.10


def test_close_runs_are_merged():
    n = np.array([2, 2, 1, 1, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1]); ov = np.zeros(len(n))
    segs = find_segments(n, ov, np.arange(len(n)) / 30.0, merge_gap=3)
    assert [(s.start_frame, s.end_frame) for s in segs] == [(2, 6), (16, 16)]


def test_tiny_spectator_boxes_are_ignored():
    n, ov = per_frame_state(_scenario(), 40, 200)
    assert n[0] == 2 and n[12] == 1


def _file():
    return L.new_file("c", 1000, 800, "black shirt", "blue shirt")


def test_labels_roundtrip_and_validation(tmp_path):
    d = _file()
    L.set_point(d, 5, 5 / 30, "A", 100.5, 200.25)
    L.set_point(d, 5, 5 / 30, "B", 300, 210, "occluded")
    L.set_point(d, 6, 6 / 30, "B", 5, 5, "missing")                    # coordinates dropped for missing
    L.add_hit(d, 6, 6 / 30, "A"); L.add_hit(d, 6, 6 / 30, "B")           # same frame replaces, not duplicates
    assert d["frames"][1]["B"] == {"x": None, "y": None, "status": "missing"} and len(d["hits"]) == 1
    assert L.labelled(d, 5)["A"]["x"] == 100.5 and L.labelled(d, 99) == {}
    L.save(d, tmp_path / "x.json"); assert L.load(tmp_path / "x.json") == d
    times = [i / 30 for i in range(10)]
    assert L.validate(d, times) == []
    d["frames"][0]["timestamp_s"] = 9.0
    d["frames"][0]["A"]["x"] = 5000
    errs = " ".join(L.validate(d, times))
    assert "does not match timeline" in errs and "outside" in errs


def test_clear_nearest_prior_and_remove_hit():
    d = _file(); L.set_point(d, 3, 0.1, "A", 1, 1); L.set_point(d, 8, 0.3, "A", 2, 2)
    assert L.nearest_prior(d, 8)["frame_index"] == 3 and L.nearest_prior(d, 3) is None
    L.clear_frame(d, 3); assert L.nearest_prior(d, 8) is None
    L.add_hit(d, 4, .1, "unknown"); assert L.remove_hit(d, 4) and not L.remove_hit(d, 4)


def test_render_draws_labels_without_touching_source():
    d = _file(); L.set_point(d, 2, .1, "A", 400, 400); L.add_hit(d, 2, .1, "B")
    src = np.full((800, 1000, 3), 50, np.uint8); before = src.copy()
    img = render(src, 2, .1, d, [{"id": 1, "start": 0, "end": 5}], False)
    assert np.array_equal(src, before) and img.shape == src.shape and not np.array_equal(img, src)


def test_windows(tmp_path):
    p = tmp_path / "o.csv"; p.write_text("segment_id,start_frame,end_frame\n1,3,10\n2,95,99\n")
    assert read_windows(p, 5, 100) == [{"id": 1, "start": 0, "end": 15}, {"id": 2, "start": 90, "end": 99}]


def test_court_homography_reproduces_its_own_points_and_refuses_unconfirmed():
    pts = {"front_left_floor": (428, 678), "front_right_floor": (1320, 678), "short_line_left": (282, 868), "short_line_right": (1468, 870)}
    cal = court.build(pts, 1100, [0, 884])
    H = np.array(cal["homography_court_to_image"])
    for name, (x, y) in court.LANDMARKS.items():
        assert court.to_image(H, x, y) == pytest.approx(pts[name], abs=1e-3)
    with pytest.raises(PermissionError):
        court.require_confirmed(cal)
    cal["status"] = "confirmed"; assert court.require_confirmed(cal) is cal


from squash_sensei.labeling import shot_labels as SL

def test_shot_labels_never_record_who_swung(tmp_path):
    d = SL.new_file("c", 1000, 800)
    SL.add_hit(d, 10, 10 / 30, (400.5, 300.25)); SL.add_hit(d, 20, 20 / 30, None); SL.add_rally(d, 5, 5 / 30, "A"); SL.add_let(d, 50, 50 / 30)
    assert set(d["hits"][0]) == {"frame_index", "timestamp_s", "click", "cannot_see"}      # no A/B field on a hit
    assert d["hits"][1]["cannot_see"] and d["hits"][1]["click"] is None
    SL.save(d, tmp_path / "s.json"); assert SL.load(tmp_path / "s.json") == d
    assert SL.validate(d, [i / 30 for i in range(100)]) == []
    assert SL.remove_at(d, 10) and len(d["hits"]) == 1
    d["rallies"][0]["server"] = "X"; assert any("server" in e for e in SL.validate(d))
