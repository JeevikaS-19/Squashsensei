"""Method D assignment / coincidence logic on synthetic masks and boxes (no SAM 2, no video)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods" / "D_sam2"))
import method_d as md
from squash_sensei.people.shared import Candidate

H, W = 200, 300


def rect(x1, y1, x2, y2):
    m = np.zeros((H, W), bool); m[y1:y2, x1:x2] = True; return m


def cand(did, box, f=0):
    return Candidate(did, f, box, 0.9, 1.0 + did, 2.0, "foot_joints", 2, True)


def joints(box, n=10):
    x1, y1, x2, y2 = box
    k = np.stack([np.linspace(x1 + 5, x2 - 5, n), np.linspace(y1 + 5, y2 - 5, n)], 1)
    return k, np.full(n, 0.9)


def run(masks, cands, poses, p=md.DEFAULTS):
    return md.assign_frame(masks, cands, lambda d: poses.get(d, (None, None))[0], lambda d: poses.get(d, (None, None))[1], p)


BA, BB = (20, 20, 80, 180), (200, 20, 260, 180)


def test_first_clean_frame_needs_two_and_iou_zero():
    c1, c2, c3 = cand(1, (0, 0, 50, 100)), cand(2, (40, 0, 90, 100)), cand(3, (100, 0, 150, 100))
    pf = {0: [c1], 1: [c1, c2], 2: [c1, c3]}      # frame 1 overlaps (IoU>0), frame 2 is clean
    assert md.first_clean_frame(pf, 0.0)[0] == 2
    assert md.first_clean_frame({0: [c1]}, 0.0) is None


def test_pick_A_B_left_rule():
    a, b = md.pick_A_B([cand(2, BB), cand(1, BA)], "left"); assert a.det_id == 1 and b.det_id == 2


def test_clear_assignment_by_joints():
    poses = {1: joints(BA), 2: joints(BB)}
    res, info = run({"A": rect(*BA), "B": rect(*BB)}, [cand(2, BB), cand(1, BA)], poses)   # candidate order must not matter
    assert res["A"]["det_id"] == 1 and res["B"]["det_id"] == 2
    assert res["A"]["state"] == res["B"]["state"] == "tracked" and not info["coincide"]


def test_swapped_masks_follow_the_mask_not_the_box_order():
    poses = {1: joints(BA), 2: joints(BB)}
    res, _ = run({"A": rect(*BB), "B": rect(*BA)}, [cand(1, BA), cand(2, BB)], poses)      # A mask sits on the right person
    assert res["A"]["det_id"] == 2 and res["B"]["det_id"] == 1


def test_masks_coincide_marks_both_uncertain():
    poses = {1: joints(BA), 2: joints(BB)}
    m = rect(*BA)
    res, info = run({"A": m, "B": m.copy()}, [cand(1, BA), cand(2, BB)], poses)
    assert info["coincide"] and info["mask_iou"] == 1.0
    assert res["A"]["state"] == "uncertain" and res["B"]["state"] == "uncertain"
    assert res["A"]["det_id"] == 1                      # only det 1 is inside the shared mask
    assert res["B"]["det_id"] == 2 and res["B"]["state"] == "uncertain"   # both detections kept, both flagged


def test_nested_mask_counts_as_coincide():
    big, small = rect(10, 10, 150, 190), rect(30, 40, 100, 150)
    assert md.masks_coincide(big, small, 0.5, 0.8)       # IoU is low but the small one is fully inside
    assert not md.masks_coincide(rect(*BA), rect(*BB), 0.5, 0.8)


def test_partial_pose_uses_only_valid_joints():
    k, s = joints(BA); s[:5] = 0.1                       # half the joints below threshold: ignored, not counted as outside
    n_in, n_val = md.joint_vote(rect(*BA), k, s, 0.3); assert (n_in, n_val) == (5, 5)


def test_box_centre_fallback_when_no_pose():
    res, _ = run({"A": rect(*BA), "B": rect(*BB)}, [cand(1, BA), cand(2, BB)], {})
    assert res["A"]["det_id"] == 1 and res["B"]["det_id"] == 2 and res["A"]["how"] == "box_centre_fallback"


def test_lost_mask_gives_missing_without_det_id():
    res, _ = run({"A": rect(*BA), "B": np.zeros((H, W), bool)}, [cand(1, BA), cand(2, BB)], {1: joints(BA), 2: joints(BB)})
    assert res["B"]["state"] == "missing" and res["B"]["det_id"] is None
    rows = md.rows_for_frame("c", 5, res)
    assert rows[1]["det_id"] is None and rows[1]["floor_x"] is None and rows[0]["state"] == "tracked"


def test_detection_outside_both_masks_is_not_assigned():
    far = (100, 20, 140, 180)
    res, _ = run({"A": rect(*BA), "B": rect(*BB)}, [cand(1, BA), cand(3, far)], {1: joints(BA), 3: joints(far)})
    assert res["A"]["det_id"] == 1 and res["B"]["state"] == "missing"


def test_rows_validate_with_shared_writer(tmp_path):
    from squash_sensei.people.shared import write_tracks, read_tracks
    poses = {1: joints(BA), 2: joints(BB)}
    rows = []
    for f in range(3):
        res, _ = run({"A": rect(*BA), "B": rect(*BB)}, [cand(1, BA, f), cand(2, BB, f)], poses)
        rows += md.rows_for_frame("c", f, res)
    write_tracks(rows, tmp_path / "t.csv"); assert len(read_tracks(tmp_path / "t.csv")) == 6


def test_config_a_rule_set_only_for_141504():
    import run_method_d as r
    p, rules = r.load_cfg(Path(__file__).resolve().parents[1] / "methods" / "D_sam2" / "config.yaml")
    assert rules["recording_2026-12-24_141504"] == "left"
    assert rules["recording_2026-12-24_141318"] is None and rules["recording_2026-12-24_140400"] is None
    assert p["coincide_iou"] == 0.5
