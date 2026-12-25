"""Method B: cut tracks at overlaps, then decide straight-through vs swap for each overlap (motion cost + torso colour cost).
Pure logic (no video, no models). The torso histogram function is injected so tests can use synthetic data."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, field
import numpy as np

LABELS = ("A", "B")


# ---------------------------------------------------------------- torso histogram
def torso_box(cand, kpts, kscores, cfg_c):
    """Torso rectangle (x1,y1,x2,y2) from shoulder (5,6) and hip (11,12) joints. Returns (box, source);
    source 'joints' or 'box_fallback' (joints missing -> upper-middle region of the person box)."""
    x1, y1, x2, y2 = cand.box
    if kpts is not None:
        ok = lambda j: kscores[j] >= cfg_c["joint_conf"]
        sh = [j for j in (5, 6) if ok(j)]; hp = [j for j in (11, 12) if ok(j)]
        if sh and hp:
            pts = np.array([kpts[j] for j in sh + hp], float)
            lx, hx = pts[:, 0].min(), pts[:, 0].max()
            ty = np.mean([kpts[j][1] for j in sh]); by = np.mean([kpts[j][1] for j in hp])
            if by > ty:
                minw = 0.25 * (x2 - x1)
                if hx - lx < minw: c = (lx + hx) / 2; lx, hx = c - minw / 2, c + minw / 2
                s = cfg_c["torso_shrink"]; w, h = hx - lx, by - ty
                return (lx + s * w, ty + s * h, hx - s * w, by - s * h), "joints"
    w, h = x2 - x1, y2 - y1
    fx, fy = cfg_c["fallback_box_x"], cfg_c["fallback_box_y"]
    return (x1 + fx[0] * w, y1 + fy[0] * h, x1 + fx[1] * w, y1 + fy[1] * h), "box_fallback"


def hsv_hist(img_bgr, box, cfg_c):
    """Normalised H-S-V histogram of the box crop, or None if the crop is too small."""
    import cv2
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if (x2 - x1) * (y2 - y1) < cfg_c["min_torso_px"]: return None
    hsv = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    b = cfg_c["hsv_bins"]
    h = cv2.calcHist([hsv], [0, 1, 2], None, b, [0, 180, 0, 256, 0, 256]).ravel()
    s = h.sum()
    return h / s if s > 0 else None


def bhattacharyya(p, q) -> float:
    """Distance in [0,1]: sqrt(1 - sum sqrt(p q))."""
    return float(np.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(p * q))))))


# ---------------------------------------------------------------- segments
@dataclass
class Seg:
    a: int; b: int
    pairs: list = field(default_factory=list)      # [(frame, [cand_local0, cand_local1])]
    labels: dict = field(default_factory=dict)     # local index -> 'A'/'B'
    start_unc: bool = False                        # uncertain from the segment start
    confirm_frame: int | None = None               # frame from which it is tracked again (None = stays uncertain)

    def state_at(self, f):
        if not self.start_unc: return "tracked"
        return "tracked" if (self.confirm_frame is not None and f >= self.confirm_frame) else "uncertain"


def _pair_cost(c, p, sw):
    return float(np.hypot(c.floor_x - p.floor_x, c.floor_y - p.floor_y)) + sw * abs((c.box[3] - c.box[1]) - (p.box[3] - p.box[1]))


def clean_segments(pf, frames, overlaps, min_anchor):
    """Cut zones = overlap ranges + clean runs shorter than min_anchor. Returns (segments [(a,b)], bad frame set)."""
    bad = set()
    for o in overlaps: bad.update(range(o["start_frame"], o["end_frame"] + 1))
    for f in frames:
        if len(pf.get(f, [])) < 2: bad.add(f)
    def runs():
        out, cur = [], None
        for f in frames:
            if f in bad:
                if cur: out.append(cur); cur = None
            else:
                if cur and f == cur[1] + 1: cur[1] = f
                else:
                    if cur: out.append(cur)
                    cur = [f, f]
        if cur: out.append(cur)
        return out
    segs = []
    for a, b in runs():
        if b - a + 1 < min_anchor: bad.update(range(a, b + 1))
        else: segs.append((a, b))
    return segs, bad


def track_segment(pf, a, b, ref=None, size_weight=0.002):
    """Local identities 0/1 inside one clean run (continuity by floor position + box height).
    First frame: ordered to match ref (two (x,y) positions) if given, else by floor_x."""
    c = list(pf[a])
    if ref is not None:
        d = lambda o: sum(np.hypot(o[i].floor_x - ref[i][0], o[i].floor_y - ref[i][1]) for i in (0, 1))
        cur = c if d(c) <= d(c[::-1]) else c[::-1]
    else:
        cur = sorted(c, key=lambda q: q.floor_x)
    pairs = [(a, cur)]
    for f in range(a + 1, b + 1):
        n = list(pf[f]); prev = pairs[-1][1]
        s0 = _pair_cost(n[0], prev[0], size_weight) + _pair_cost(n[1], prev[1], size_weight)
        s1 = _pair_cost(n[1], prev[0], size_weight) + _pair_cost(n[0], prev[1], size_weight)
        pairs.append((f, n if s0 <= s1 else n[::-1]))
    return pairs


def side_stats(pairs, times, mc):
    """Per local track: fitted position at the boundary frame and velocity (m/s) over the given pairs."""
    out = []
    for i in (0, 1):
        t = np.array([times[f] for f, _ in pairs]); x = np.array([p[i].floor_x for _, p in pairs]); y = np.array([p[i].floor_y for _, p in pairs])
        if len(t) >= 3 and np.ptp(t) > 0:
            kx, ky = np.polyfit(t, x, 1), np.polyfit(t, y, 1); v = np.array([kx[0], ky[0]])
            sp = np.hypot(*v)
            if sp > mc["max_speed_mps"]: v = v * mc["max_speed_mps"] / sp
            out.append({"t": t[-1], "pos": np.array([np.polyval(kx, t[-1]), np.polyval(ky, t[-1])]), "vel": v})
        else:
            out.append({"t": t[-1], "pos": np.array([x[-1], y[-1]]), "vel": np.zeros(2)})
    return out


def pooled_hist(pairs, i, hist_fn):
    hs = [h for f, p in pairs if (h := hist_fn(f, p[i])) is not None]
    return (np.mean(hs, axis=0) if hs else None), len(hs)


def decide(pre_pairs, post_pairs, times, hist_fn, cfg):
    """Cost of 'straight' (post local j = pre local j) vs 'swap'. Returns a dict with all components."""
    mc, cc = cfg["motion"], cfg["colour"]; K = cfg["segments"]["anchor_frames"]; P = cfg["segments"]["post_pos_frames"]
    pre = side_stats(pre_pairs[-K:], times, mc)
    post_first = post_pairs[:P]
    post_pos = [np.mean([[p[i].floor_x, p[i].floor_y] for _, p in post_first], axis=0) for i in (0, 1)]
    gap_s = float(times[post_pairs[0][0]] - times[pre_pairs[-1][0]])
    w = 1.0 / (1.0 + gap_s / mc["trust_tau_s"])
    pred = [pre[i]["pos"] + pre[i]["vel"] * gap_s for i in (0, 1)]
    dist = lambda i, j: min(float(np.hypot(*(pred[i] - post_pos[j]))) / mc["dist_norm_m"], mc["dist_cap"])
    motion = {"straight": w * (dist(0, 0) + dist(1, 1)), "swap": w * (dist(0, 1) + dist(1, 0))}
    hp = [pooled_hist(pre_pairs[-K:], i, hist_fn) for i in (0, 1)]
    hq = [pooled_hist(post_pairs[:K], i, hist_fn) for i in (0, 1)]
    colour_ok = all(h[0] is not None for h in hp + hq)
    if colour_ok:
        d = lambda i, j: bhattacharyya(hp[i][0], hq[j][0])
        colour = {"straight": d(0, 0) + d(1, 1), "swap": d(0, 1) + d(1, 0)}
    else:
        colour = {"straight": 0.0, "swap": 0.0}
    total = {k: mc["weight"] * motion[k] + cc["weight"] * colour[k] for k in ("straight", "swap")}
    choice = "straight" if total["straight"] <= total["swap"] else "swap"
    hi = max(total.values())
    uncertain = hi <= 0 or abs(total["straight"] - total["swap"]) <= cfg["decision"]["uncertain_margin"] * hi
    return {"choice": choice, "uncertain": bool(uncertain), "motion": motion, "colour": colour, "total": total,
            "colour_available": bool(colour_ok), "gap_s": gap_s, "motion_trust": w}


def reconnect_evidence(pre_pairs, post_pairs, choice, hist_fn, cfg):
    """Colour-only re-check with the long overlap-free window after an uncertain overlap. True if it favours `choice` by more than the margin."""
    R, st = cfg["reconnect"]["frames"], cfg["reconnect"]["step"]
    pre = pre_pairs[-R::st] if len(pre_pairs) >= 1 else []
    post = post_pairs[:R:st]
    hp = [pooled_hist(pre, i, hist_fn)[0] for i in (0, 1)]; hq = [pooled_hist(post, i, hist_fn)[0] for i in (0, 1)]
    if any(h is None for h in hp + hq): return False
    d = lambda i, j: bhattacharyya(hp[i], hq[j])
    cs, cx = d(0, 0) + d(1, 1), d(0, 1) + d(1, 0)
    mine, other = (cs, cx) if choice == "straight" else (cx, cs)
    hi = max(mine, other)
    return hi > 0 and mine < other and (other - mine) > cfg["decision"]["uncertain_margin"] * hi


# ---------------------------------------------------------------- inside overlaps
def assign_clear(cands, cur, gate, ratio):
    """Keep detections inside an overlap only if they can be assigned clearly to a label, else {} (missing)."""
    cands = list(cands)[:2]
    if not cands or not cur: return {}
    labs = list(cur)
    d = lambda c, l: float(np.hypot(c.floor_x - cur[l][0], c.floor_y - cur[l][1]))
    if len(cands) == 1 or len(labs) == 1:
        c = cands[0]; ds = sorted((d(c, l), l) for l in labs)
        if ds[0][0] > gate: return {}
        if len(ds) > 1 and ds[1][0] < ratio * ds[0][0]: return {}
        return {ds[0][1]: (c, ds[1][0] / max(ds[0][0], 1e-6) if len(ds) > 1 else 9.0)}
    opts = []
    for perm in itertools.permutations(labs, 2):
        ds = [d(c, l) for c, l in zip(cands, perm)]; opts.append((sum(ds), max(ds), perm))
    opts.sort(key=lambda o: o[0])
    best, other = opts[0], opts[1]
    if best[1] > gate or other[0] < ratio * best[0]: return {}
    r = other[0] / max(best[0], 1e-6)
    return {l: (c, r) for c, l in zip(cands, best[2])}


def chain(pf, frames, start_pos, cfg):
    """Walk through `frames` (in the order given) from known start positions; return {frame: {label: (cand, ratio)}}."""
    ic = cfg["in_overlap"]; cur = dict(start_pos); out = {}
    for f in frames:
        a = assign_clear(pf.get(f, []), cur, ic["gate_m"], ic["clear_ratio"])
        if a:
            out[f] = a
            for l, (c, _) in a.items(): cur[l] = (c.floor_x, c.floor_y)
    return out


# ---------------------------------------------------------------- whole clip
def run_method_b(pf, overlaps, times, hist_fn, cfg, clip_id, frame_range):
    """Returns (rows, info). rows follow shared.OUT_COLUMNS, A and B for every frame in frame_range."""
    cfgb = cfg
    frames = list(range(frame_range[0], frame_range[1] + 1))
    seg_ranges, bad = clean_segments(pf, frames, overlaps, cfgb["segments"]["min_anchor_frames"])
    sw = cfgb["tracker"]["size_weight"]
    segs, decisions = [], []
    for n, (a, b) in enumerate(seg_ranges):
        if n == 0:
            seg = Seg(a, b, track_segment(pf, a, b, None, sw)); seg.labels = {0: "A", 1: "B"}
        else:
            prev = segs[-1]; K = cfgb["segments"]["anchor_frames"]
            st = side_stats(prev.pairs[-K:], times, cfgb["motion"])
            seg = Seg(a, b, track_segment(pf, a, b, [st[0]["pos"], st[1]["pos"]], sw))
            dec = decide(prev.pairs, seg.pairs, times, hist_fn, cfgb)
            seg.labels = dict(prev.labels) if dec["choice"] == "straight" else {0: prev.labels[1], 1: prev.labels[0]}
            prev_unc = prev.start_unc and prev.confirm_frame is None
            seg.start_unc = prev_unc or dec["uncertain"]
            confirmed = False
            if seg.start_unc and not prev_unc and len(seg.pairs) >= cfgb["reconnect"]["frames"]:
                if reconnect_evidence(prev.pairs, seg.pairs, dec["choice"], hist_fn, cfgb):
                    seg.confirm_frame = a + cfgb["reconnect"]["frames"] - 1; confirmed = True
            dec.update({"overlap_start": prev.b + 1, "overlap_end": a - 1, "n_zone_frames": a - prev.b - 1,
                        "state_after": "uncertain" if seg.start_unc else "tracked", "reconnect_confirmed": confirmed,
                        "carried_uncertain": bool(prev_unc)})
            decisions.append(dec)
        segs.append(seg)

    rows = {}
    def put(f, lab, c, state, conf):
        rows[(f, lab)] = dict(clip_id=clip_id, frame=f, player=lab, det_id=int(c.det_id), floor_x=float(c.floor_x), floor_y=float(c.floor_y),
                              state=state, confidence=float(conf) * (1.0 if state == "tracked" else 0.5))
    for s in segs:
        for f, pair in s.pairs:
            for i in (0, 1): put(f, s.labels[i], pair[i], s.state_at(f), pair[i].confidence)
    # zones: before first segment, between segments, after last segment
    zones = []
    if not segs: zones.append((None, None, frames))
    else:
        if segs[0].a > frames[0]: zones.append((None, segs[0], list(range(frames[0], segs[0].a))))
        for p, q in zip(segs, segs[1:]):
            if q.a > p.b + 1: zones.append((p, q, list(range(p.b + 1, q.a))))
        if segs[-1].b < frames[-1]: zones.append((segs[-1], None, list(range(segs[-1].b + 1, frames[-1] + 1))))
    def pos_of(seg, which):
        pair = seg.pairs[-1][1] if which == "end" else seg.pairs[0][1]
        return {seg.labels[i]: (pair[i].floor_x, pair[i].floor_y) for i in (0, 1)}
    n_kept = n_zone = 0
    for p, q, zf in zones:
        if not zf: continue
        if p is not None and q is not None: h = (len(zf) + 1) // 2; fwd, bwd = zf[:h], zf[h:]
        elif p is not None: fwd, bwd = zf, []
        elif q is not None: fwd, bwd = [], zf
        else: fwd, bwd = [], []
        res = []
        if p is not None and fwd:
            r = chain(pf, fwd, pos_of(p, "end"), cfgb); st = p.state_at(p.b); res += [(f, a, st) for f, a in r.items()]
        if q is not None and bwd:
            r = chain(pf, bwd[::-1], pos_of(q, "start"), cfgb); st = q.state_at(q.a); res += [(f, a, st) for f, a in r.items()]
        for f, a, st in res:
            for lab, (c, ratio) in a.items(): put(f, lab, c, st, c.confidence)
        n_zone += len(zf)
    out = []
    for f in frames:
        for lab in LABELS:
            out.append(rows.get((f, lab)) or dict(clip_id=clip_id, frame=f, player=lab, det_id=None, floor_x=None, floor_y=None, state="missing", confidence=0.0))
    info = {"n_segments": len(segs), "segments": [(s.a, s.b) for s in segs], "decisions": decisions,
            "n_zone_frames": sum(len(z[2]) for z in zones), "zone_frames_kept": sum(1 for (f, l), r in rows.items() if f in bad)}
    return out, info
