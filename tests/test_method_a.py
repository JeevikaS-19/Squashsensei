import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods" / "A_botsort"))
from method_a import Assigner, Dets


def test_first_two_ids_become_a_and_b():
    a = Assigner(); r = a.step(0, [(7, (1, 1)), (9, (5, 5))])
    assert r == {"A": 0, "B": 1}; assert a.tid == {"A": 7, "B": 9}


def test_known_ids_keep_players_when_order_changes():
    a = Assigner(); a.step(0, [(7, (1, 1)), (9, (5, 5))]); r = a.step(1, [(9, (5, 5)), (7, (1, 1))])
    assert r == {"B": 0, "A": 1}


def test_new_id_goes_to_vanished_player():
    a = Assigner(); a.step(0, [(7, (1, 1)), (9, (5, 5))])
    r = a.step(1, [(9, (5, 5)), (12, (4, 4))])   # 7 vanished, 12 is new -> A, even though 12 is nearer B's last position
    assert r == {"B": 0, "A": 1} and a.tid["A"] == 12


def test_both_vanished_nearest_last_seen():
    a = Assigner(); a.step(0, [(7, (1, 1)), (9, (5, 5))])
    r = a.step(1, [(20, (4.5, 4.5))]); assert r == {"B": 0}
    assert a.tid["B"] == 20 and a.tid["A"] == 7


def test_missing_player_not_filled():
    a = Assigner(); a.step(0, [(7, (1, 1)), (9, (5, 5))]); r = a.step(1, [(7, (1, 1))]); assert r == {"A": 0}


def test_third_id_ignored_when_both_present():
    a = Assigner(); a.step(0, [(7, (1, 1)), (9, (5, 5))])
    r = a.step(1, [(7, (1, 1)), (9, (5, 5)), (30, (3, 3))]); assert set(r) == {"A", "B"} and a.log[-1][1] == "extra_id_ignored"


def test_dets_resultslike():
    d = Dets([[0, 0, 10, 20], [5, 5, 15, 25]], [0.9, 0.2]); assert len(d) == 2
    assert np.allclose(d.xywh[0], [5, 10, 10, 20]); sub = d[d.conf > 0.5]; assert len(sub) == 1 and sub.cls.shape == (1,)
