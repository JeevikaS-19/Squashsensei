import numpy as np, pytest
from squash_sensei.calibration import court, walls as w

def _camera():   # a synthetic high-back camera looking at the front wall
    K = np.array([[1500, 0, 866], [0, 1500, 560], [0, 0, 1.0]])
    C = np.array([3.2, 14.0, 4.5]); f = np.array([0, -1, -0.12]); f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); d = np.cross(r, f)
    R = np.array([r, -d, f]); return K @ np.c_[R, -R @ C]

def _scenario(noise=0.0, seed=0):
    rng = np.random.default_rng(seed); P = _camera()
    j = lambda p: np.asarray(p) + rng.normal(0, noise, 2)
    line = lambda a, b, n=8: [j(project) for project in w.project(P, np.array(a) + (np.array(b) - np.array(a)) * np.linspace(0, 1, n)[:, None])]
    clicks = {"front_out": line([0, 0, 4.57], [6.4, 0, 4.57]), "front_service": line([0, 0, 1.78], [6.4, 0, 1.78]),
              "front_tin": line([0, 0, 0.43], [6.4, 0, 0.43]), "front_left_edge": line([0, 0, 0], [0, 0, 4.57]),
              "front_right_edge": line([6.4, 0, 0], [6.4, 0, 4.57]), "left_out": line([0, 0, 4.57], [0, 5, 4.57 - 0.25 * 5]),
              "right_out": line([6.4, 0, 4.57], [6.4, 5, 4.57 - 0.25 * 5])}
    clicks = {k: [list(p) for p in v] for k, v in clicks.items()}
    H = np.array(court.homography({n: tuple(w.project(P, [[*court.LANDMARKS[n], 0]])[0]) for n in court.LANDMARKS}))
    return P, clicks, H

def test_recovers_known_heights_from_clean_clicks():
    P, clicks, H = _scenario()
    r = w.solve(clicks, H)
    assert r["lines"]["front_service"]["height_m"] == pytest.approx(1.78, abs=0.01)
    assert r["lines"]["front_tin"]["height_m"] == pytest.approx(0.43, abs=0.01)
    assert r["lines"]["left_out"]["z_at_back_m"] == pytest.approx(4.57 - 0.25 * 9.75, abs=0.05)
    assert r["cross_check"]["consistent"]

def test_a_non_regulation_tin_is_measured_not_assumed():
    P, clicks, H = _scenario()
    pts = w.project(P, np.array([[0, 0, 0.55], [6.4, 0, 0.55]])); clicks["front_tin"] = [list(a + (b - a) * t) for a, b in [pts] for t in np.linspace(0, 1, 8)]
    assert w.solve(clicks, H)["lines"]["front_tin"]["height_m"] == pytest.approx(0.55, abs=0.015)

def test_noisy_clicks_stay_close():
    errs = []
    for s in range(20):
        P, clicks, H = _scenario(noise=1.0, seed=s); r = w.solve(clicks, H)
        errs.append(abs(r["lines"]["front_service"]["height_m"] - 1.78))
    assert np.median(errs) < 0.05

def test_wrong_scale_assumption_is_caught_by_the_cross_check():
    P, clicks, H = _scenario()
    assert not w.solve(clicks, H, anchor_out=5.6)["cross_check"]["consistent"]

def test_missing_anchor_lines_are_refused():
    P, clicks, H = _scenario(); del clicks["front_right_edge"]
    with pytest.raises(ValueError):
        w.solve(clicks, H)

def test_backproject_round_trip():
    P = _camera(); X = np.array([2.0, 0.0, 1.3]); assert w.backproject(P, w.project(P, [X])[0], "front") == pytest.approx(X, abs=1e-6)
    X = np.array([6.4, 3.0, 2.0]); assert w.backproject(P, w.project(P, [X])[0], "right") == pytest.approx(X, abs=1e-6)
