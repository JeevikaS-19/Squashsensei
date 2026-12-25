import pandas as pd
from squash_sensei.people.scoring import score_method, player_outcome, overall

def T(rows): return pd.DataFrame(rows, columns=["frame", "player", "det_id", "state"])
def both(f, a, b, sa="tracked", sb="tracked"): return [[f, "A", a, sa], [f, "B", b, sb]]

# truth: det 1 = A, det 2 = B before the overlap (frame 10), after it (frame 30) det 11 = A, det 12 = B
TRUTH = {10: {"A": 1, "B": 2}, 30: {"A": 11, "B": 12}}
OV = [{"segment_id": 1, "start_frame": 15, "end_frame": 25, "n_frames": 11}]

def test_right_identity_through_an_overlap():
    r = score_method(T(both(10, 1, 2) + both(30, 11, 12)), TRUTH, OV)
    assert r["overlap_outcomes"]["right"] == 1 and r["longest_overlap_right_frames"] == 11
    assert r["labelled_frames_both_players_right"] == {"inside_overlap": 0, "outside_overlap": 2}

def test_swap_is_reported_as_swapped_not_uncertain():
    r = score_method(T(both(10, 1, 2) + both(30, 12, 11)), TRUTH, OV)
    assert r["overlap_outcomes"]["swapped"] == 1 and r["overlap_outcomes"]["right"] == 0 and r["longest_overlap_right_frames"] == 0

def test_uncertain_and_missing():
    r = score_method(T(both(10, 1, 2) + both(30, 11, None, sb="uncertain")), TRUTH, OV)
    assert r["overlap_outcomes"]["uncertain"] == 1
    r = score_method(T(both(10, 1, 2) + [[30, "A", 11, "tracked"], [30, "B", None, "missing"]]), TRUTH, OV)
    assert r["overlap_outcomes"]["uncertain"] == 1 and r["frames_with_a_missing_player"] == 1 and r["missing_rows"] == {"A": 0, "B": 1}

def test_method_wrong_before_the_overlap_is_not_blamed():
    r = score_method(T(both(10, 2, 1) + both(30, 11, 12)), TRUTH, OV)
    assert r["overlap_outcomes"]["started_wrong"] == 1

def test_no_label_after_overlap():
    r = score_method(T(both(10, 1, 2)), {10: {"A": 1, "B": 2}}, OV)
    assert r["overlap_outcomes"]["no_label"] == 1

def test_player_outcomes_direct():
    assert player_outcome((1, "tracked"), 1, 2) == "right" and player_outcome((2, "tracked"), 1, 2) == "swapped"
    assert player_outcome((9, "tracked"), 1, 2) == "wrong" and player_outcome(None, 1, 2) == "missing"
    assert overall({"A": "right", "B": "uncertain"}) == "uncertain" and overall({}) == "no_label"

def test_inside_vs_outside_overlap_counts():
    t = {20: {"A": 5, "B": 6}, 40: {"A": 7, "B": 8}}
    r = score_method(T(both(20, 5, 6) + both(40, 8, 7)), t, OV)
    assert r["labelled_frames_both_players_right"] == {"inside_overlap": 1, "outside_overlap": 0}
    assert r["player_frame_outcomes"]["outside_overlap"] == {"swapped": 2}


def test_letters_fixed_once_from_first_labelled_frame():
    # method named the players the other way round from frame 10 on, never swaps afterwards
    r = score_method(T(both(10, 2, 1) + both(30, 12, 11)), TRUTH, OV, fix_letters=True)
    assert r["letter_mapping"] == "flipped" and r["overlap_outcomes"]["right"] == 1
    # a real swap across the overlap must still show as swapped after the one-off fix
    r = score_method(T(both(10, 2, 1) + both(30, 11, 12)), TRUTH, OV, fix_letters=True)
    assert r["overlap_outcomes"]["swapped"] == 1
