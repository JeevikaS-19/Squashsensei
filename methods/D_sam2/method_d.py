"""Method D: SAM 2.1 silhouette tracking. Pure logic (no SAM 2 import): first clean frame, mask->detection
assignment, mask coincidence, state/row building. Tested on synthetic masks in tests/test_method_d.py.
The SAM 2 calls live in run_method_d.py.  Never reads identity labels; reads only the cache via people.shared."""
from __future__ import annotations
import itertools
import numpy as np

DEFAULTS = dict(
    first_frame_max_iou=0.0,      # "two candidates, IoU 0" (doc: first clean frame)
    joint_conf=0.30,              # a joint counts for the vote above this score (same as pose.foot_conf)
    min_joint_frac=0.30,          # share of a detection's valid joints that must lie in the mask to claim it
    coincide_iou=0.5,             # mask-mask IoU above which both masks are taken to sit on one person
    coincide_containment=0.8,     # or: smaller mask is this much inside the other
    min_mask_px=200,              # a mask smaller than this counts as lost -> player missing
    a_rule="left",                # who is A on the first frame: 'left' = smaller box x-centre (config; Jeev picks A in the real protocol)
)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def first_clean_frame(pf: dict, max_iou=0.0):
    """First frame (in key order) with exactly two candidates whose boxes have IoU <= max_iou. Returns (frame, [c1, c2]) or None."""
    for f in sorted(pf):
        c = pf[f]
        if len(c) == 2 and box_iou(c[0].box, c[1].box) <= max_iou:
            return f, list(c)
    return None


def pick_A_B(cands, rule="left"):
    """Return (candA, candB). Rule 'left': the box further left in the image is A. This is a placeholder for Jeev's choice
    (the doc says Jeev says who A is at the first frame); noted in notes.md."""
    if rule == "left":
        s = sorted(cands, key=lambda c: (c.box[0] + c.box[2]) / 2)
    elif rule == "right":
        s = sorted(cands, key=lambda c: -(c.box[0] + c.box[2]) / 2)
    else:
        raise ValueError(rule)
    return s[0], s[1]


def mask_iou(m1, m2):
    i = np.logical_and(m1, m2).sum(); u = np.logical_or(m1, m2).sum()
    return float(i / u) if u else 0.0


def masks_coincide(m1, m2, iou_thr, cont_thr):
    """True if the two masks mostly coincide (high IoU, or the smaller one lies mostly inside the other)."""
    a1, a2 = int(m1.sum()), int(m2.sum())
    if a1 == 0 or a2 == 0:
        return False
    inter = int(np.logical_and(m1, m2).sum())
    return mask_iou(m1, m2) > iou_thr or inter / min(a1, a2) > cont_thr


def joint_vote(mask, kpts, kscores, conf):
    """(n_inside, n_valid) for joints with score>=conf. Joints outside the image count as outside."""
    if kpts is None:
        return 0, 0
    h, w = mask.shape; n_in = n_val = 0
    for (x, y), s in zip(kpts, kscores):
        if s < conf:
            continue
        n_val += 1
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h and mask[yi, xi]:
            n_in += 1
    return n_in, n_val


def score_candidate(mask, cand, kpts, kscores, conf):
    """Fraction of the detection's joints inside the mask. Fallback (no pose / no valid joints): box centre inside mask -> 1.0 else 0.0.
    Returns (score, method) with method 'joints' or 'box_centre_fallback'."""
    n_in, n_val = joint_vote(mask, kpts, kscores, conf)
    if n_val > 0:
        return n_in / n_val, "joints"
    h, w = mask.shape
    cx, cy = int(round((cand.box[0] + cand.box[2]) / 2)), int(round((cand.box[1] + cand.box[3]) / 2))
    inside = 0 <= cx < w and 0 <= cy < h and bool(mask[cy, cx])
    return (1.0 if inside else 0.0), "box_centre_fallback"


def assign_frame(masks: dict, cands, kpts_of, kscores_of, p=DEFAULTS):
    """masks: {'A': bool[H,W], 'B': bool[H,W]}. cands: candidates of this frame (<=2 from people.shared).
    kpts_of/kscores_of: det_id -> arrays or None.  Returns {player: dict(det_id, cand, state, confidence, how)} and info dict.
    Rules:
      - mask smaller than min_mask_px -> that player 'missing' (SAM lost it); nothing is filled in.
      - each detection goes to the player whose mask holds the larger share of its joints; one detection per player
        (best joint assignment over the <=2 detections); share below min_joint_frac -> not assigned (missing, no det_id).
      - masks coincide -> both players uncertain (doc step 5); the min_joint_frac gate is dropped, the one-to-one best
        assignment is kept but flagged uncertain, because identity from masks is meaningless in that frame.
    """
    pl = ("A", "B")
    info = {"mask_iou": mask_iou(masks["A"], masks["B"]),
            "area_A": int(masks["A"].sum()), "area_B": int(masks["B"].sum())}
    alive = {k: info[f"area_{k}"] >= p["min_mask_px"] for k in pl}
    coincide = alive["A"] and alive["B"] and masks_coincide(masks["A"], masks["B"], p["coincide_iou"], p["coincide_containment"])
    info["coincide"] = bool(coincide)
    # score matrix
    S = {}; how = {}
    for ci, c in enumerate(cands):
        for k in pl:
            if not alive[k]:
                S[(ci, k)] = 0.0; how[(ci, k)] = "mask_lost"; continue
            S[(ci, k)], how[(ci, k)] = score_candidate(masks[k], c, kpts_of(c.det_id), kscores_of(c.det_id), p["joint_conf"])
    # best one-to-one assignment: maximise summed score; keep only pairs above min_joint_frac
    best, best_v = {}, -1.0
    idx = list(range(len(cands)))
    for a_choice in idx + [None]:
        for b_choice in idx + [None]:
            if a_choice is not None and a_choice == b_choice:
                continue
            v = (S[(a_choice, "A")] if a_choice is not None else 0) + (S[(b_choice, "B")] if b_choice is not None else 0)
            if v > best_v + 1e-12:
                best_v, best = v, {"A": a_choice, "B": b_choice}
    out = {}
    for k in pl:
        ci = best.get(k)
        if not alive[k]:
            out[k] = dict(det_id=None, cand=None, state="missing", confidence=0.0, how="mask_lost"); continue
        if ci is None or (S[(ci, k)] < p["min_joint_frac"] and not coincide):
            out[k] = dict(det_id=None, cand=None, state="missing", confidence=0.0, how="no_detection_in_mask"); continue
        c = cands[ci]; sc = S[(ci, k)]
        # a detection that the other mask also claims about as strongly is ambiguous
        other = "B" if k == "A" else "A"
        ambiguous = S[(ci, other)] >= p["min_joint_frac"] and abs(S[(ci, other)] - sc) < 0.2
        state = "uncertain" if (coincide or ambiguous) else "tracked"
        out[k] = dict(det_id=int(c.det_id), cand=c, state=state, confidence=float(sc) * (0.5 if state == "uncertain" else 1.0), how=how[(ci, k)])
    if coincide:   # doc step 5: both uncertain
        for k in pl:
            if out[k]["state"] == "tracked":
                out[k]["state"] = "uncertain"; out[k]["confidence"] *= 0.5
    return out, info


def rows_for_frame(clip_id, frame, res):
    rows = []
    for k in ("A", "B"):
        r = res[k]; c = r["cand"]
        rows.append(dict(clip_id=clip_id, frame=frame, player=k,
                         det_id=r["det_id"] if r["state"] != "missing" else None,
                         floor_x=c.floor_x if c is not None and r["state"] != "missing" else None,
                         floor_y=c.floor_y if c is not None and r["state"] != "missing" else None,
                         state=r["state"], confidence=r["confidence"]))
    return rows


def box_to_xyxy(box):
    return np.array([float(box[0]), float(box[1]), float(box[2]), float(box[3])], dtype=np.float32)
