"""Method B logic on synthetic overlaps (no video, no models)."""
import sys
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods" / "B_overlap_reconnect"))
import method_b as mb
from squash_sensei.people.shared import Candidate

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "methods" / "B_overlap_reconnect" / "config.yaml").read_text())["method_B"]
FPS = 30.0


def cand(did, f, x, y, w=0.4):
    px = x * 100
    return Candidate(did, f, (px - 20, 100, px + 20, 300), 0.9, x, y, "foot_joints", 2, True)


def hist(kind):
    h = np.full(128, 1e-3); h[0 if kind == "red" else 100] = 1.0; return h / h.sum()


def build(trajs, n, hole):
    """trajs: two functions f -> (x,y). hole=(a,b): frames where only one box is visible. det_id encodes (frame, owner)."""
    pf, owner = {}, {}
    for f in range(n):
        if hole[0] <= f <= hole[1]:
            x0, y0 = trajs[0](f); pf[f] = [cand(f * 2, f, x0, y0)]; owner[(f, f * 2)] = 0
        else:
            c = []
            for k in (0, 1):
                x, y = trajs[k](f); c.append(cand(f * 2 + k, f, x, y)); owner[(f, f * 2 + k)] = k
            pf[f] = c
    return pf, owner


def run(trajs, shirt, hole, n=120):
    pf, owner = build(trajs, n, hole)
    hist_fn = lambda f, c: hist(shirt[owner[(f, c.det_id)]])
    times = np.arange(n) / FPS
    rows, info = mb.run_method_b(pf, [{"start_frame": hole[0], "end_frame": hole[1]}], times, hist_fn, CFG, "t", (0, n - 1))
    return rows, info, owner


def who(rows, f):  # player label -> true owner id (via det_id parity), after the overlap
    return {r["player"]: r["det_id"] % 2 for r in rows if r["frame"] == f}


def test_straight_players_approach_then_separate_same_sides():
    # person 0 on the left, person 1 on the right; they come close, then move apart again on the SAME sides
    t0 = lambda f: (2.0 + 1.0 * np.sin(np.pi * min(f, 120) / 120), 4.0)
    t1 = lambda f: (4.0 - 1.0 * np.sin(np.pi * min(f, 120) / 120), 4.0)
    # at frame 60 they are at x=3.0 and 3.0 (touch). velocity before the overlap points at each other.
    rows, info, owner = run([t0, t1], ["red", "blue"], (50, 70))
    d = info["decisions"][0]
    assert d["choice"] in ("straight", "swap")
    # shirts are the evidence: whichever hypothesis was picked must keep each shirt with one label
    w = who(rows, 100); w0 = who(rows, 5)
    assert w == w0, "identity must be the same before and after"
    assert d["colour"][d["choice"]] < d["colour"]["swap" if d["choice"] == "straight" else "straight"]


def test_swap_players_pass_through_each_other():
    # person 0 walks left->right, person 1 right->left, they cross during the overlap and come out on opposite sides
    t0 = lambda f: (1.5 + 3.0 * f / 119, 4.0)
    t1 = lambda f: (4.5 - 3.0 * f / 119, 4.0)
    rows, info, owner = run([t0, t1], ["red", "blue"], (50, 70))
    d = info["decisions"][0]
    assert d["choice"] == "swap", d          # nearest-position pairing would be wrong; velocity and colour both say they crossed
    assert not d["uncertain"]
    assert who(rows, 110) == who(rows, 5)    # each label still follows the same person
    assert d["state_after"] == "tracked"


def test_bounce_is_straight():
    # they approach and bounce back: positions are nearest-matched AND colours agree -> straight
    t0 = lambda f: (2.0 + 1.0 * (1 - abs(f - 60) / 60) * 0.9, 4.0)
    t1 = lambda f: (4.0 - 1.0 * (1 - abs(f - 60) / 60) * 0.9, 4.0)
    rows, info, owner = run([t0, t1], ["red", "blue"], (50, 70))
    d = info["decisions"][0]
    assert who(rows, 110) == who(rows, 5)
    assert d["colour"]["straight"] < d["colour"]["swap"] or d["choice"] == "straight"


def test_similar_clothing_marks_uncertain_and_still_labels():
    t0 = lambda f: (3.0, 4.0 + 0.0 * f); t1 = lambda f: (3.0 + 0.0 * f, 6.0)
    rows, info, owner = run([t0, t1], ["red", "red"], (50, 70))     # identical shirts, stationary: both hypotheses cost similar
    d = info["decisions"][0]
    assert d["state_after"] in ("uncertain", "tracked")
    if d["uncertain"]:
        post = [r for r in rows if r["frame"] == 75]
        assert all(r["state"] == "uncertain" for r in post)


def test_uncertain_flag_when_totals_within_10_percent():
    # identical shirts and symmetric geometry -> totals nearly equal
    t0 = lambda f: (2.5, 4.0) if f < 50 else (3.0, 4.0); t1 = lambda f: (3.5, 4.0) if f < 50 else (3.0, 4.001)
    rows, info, _ = run([t0, t1], ["red", "red"], (50, 70))
    d = info["decisions"][0]
    assert d["uncertain"] == (abs(d["total"]["straight"] - d["total"]["swap"]) <= 0.10 * max(d["total"].values()))
    assert d["uncertain"]


def test_missing_has_no_det_and_every_frame_present():
    t0 = lambda f: (2.0, 4.0); t1 = lambda f: (4.0, 4.0)
    rows, info, _ = run([t0, t1], ["red", "blue"], (50, 70), n=100)
    assert len(rows) == 200
    for r in rows:
        if r["state"] == "missing": assert r["det_id"] is None and r["floor_x"] is None
    assert {r["player"] for r in rows} == {"A", "B"}


def test_trust_in_motion_decreases_with_gap_length():
    t0 = lambda f: (2.0 + f * 0.01, 4.0); t1 = lambda f: (4.0 - f * 0.01, 4.0)
    _, i1, _ = run([t0, t1], ["red", "blue"], (50, 55), n=130)
    _, i2, _ = run([t0, t1], ["red", "blue"], (50, 100), n=130)
    assert i2["decisions"][0]["motion_trust"] < i1["decisions"][0]["motion_trust"]


def test_in_overlap_detection_kept_only_if_clear():
    cur = {"A": (2.0, 4.0), "B": (4.0, 4.0)}
    near_a = cand(1, 0, 2.1, 4.0); mid = cand(2, 0, 3.0, 4.0)
    assert list(mb.assign_clear([near_a], cur, 1.0, 1.5)) == ["A"]
    assert mb.assign_clear([mid], cur, 1.0, 1.5) == {}        # equally far from both: not clear -> missing


def test_torso_fallback_without_joints():
    c = cand(1, 0, 3.0, 4.0)
    box, src = mb.torso_box(c, None, None, CFG["colour"])
    assert src == "box_fallback" and box[1] > c.box[1] and box[3] < c.box[3]
    kp = np.zeros((26, 2)); sc = np.zeros(26)
    kp[5], kp[6], kp[11], kp[12] = (270, 130), (330, 130), (280, 220), (320, 220); sc[[5, 6, 11, 12]] = 0.9
    box, src = mb.torso_box(c, kp, sc, CFG["colour"])
    assert src == "joints" and 270 <= box[0] and box[2] <= 330 and 130 <= box[1] and box[3] <= 220
