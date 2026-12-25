"""Interactive A/B + hit labelling window (OpenCV HighGUI). Thin layer over identity_labels.

Run:  python -m squash_sensei label-identity <video> --clip-id <id> --overlaps <overlaps.csv> --a "black shirt" --b "blue shirt"
The first run builds a display cache (JPEG copies of every frame, same pixel size as the source; labels are
stored in ORIGINAL pixel coordinates regardless of window scaling). Labels autosave on every change.
"""
from __future__ import annotations
import csv
from pathlib import Path
import cv2, numpy as np
from . import identity_labels as L
from . import shot_labels as SL
from .click_window import DisplayMap, open_window, place_window, window_fits
from ..ingestion.video_loader import VideoSource

HELP = ["h = HIT: then LEFT-click the player who is swinging   c = HIT but cannot see who   H = delete hit/rally/let on this frame",
        "r then a / b = RALLY START with server A / B   l = LET (restarts the shot count)   (hits never record A/B; only the server does)",
        "LEFT click = player A (mid-hip)   RIGHT click = player B", "o = next clicks are OCCLUDED (toggle)   1 / 2 = A / B not in frame",
        "u = clear this frame   k = copy A,B from previous labelled frame", ", . = +-1 frame   [ ] = +-5   - = +-30 (also arrow keys, slider)",
        "n / p = next / previous overlap window   0 = jump to clip start", "h = HIT by A / B / unknown   H = delete hit here",
        "b = show/hide detector boxes   ? = help   s = save   q = save+quit"]
COL = {"A": (40, 40, 255), "B": (255, 120, 20)}

def build_cache(video, cache_dir, n_frames, quality=92):
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    if len(list(cache_dir.glob("*.jpg"))) >= n_frames: return
    with VideoSource(video) as s:
        for i, f in s.iter_frames():
            cv2.imwrite(str(cache_dir / f"{i:06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, quality])

def render(frame, idx, t, data, windows, occluded_mode, show_help=False, boxes=None, scale=1.0, hit_pending=False, hover=None, shots=None):
    """Pure drawing function: returns the display image. Coordinates in/out are original pixels."""
    img = frame.copy(); lab = L.labelled(data, idx)
    prior = L.nearest_prior(data, idx)
    for k in L.WHO:
        if k not in lab and prior and prior.get(k) and prior[k]["status"] != "missing":
            cv2.circle(img, (int(prior[k]["x"]), int(prior[k]["y"])), 16, COL[k], 1, cv2.LINE_AA)   # hollow ghost = previous label
    for k, p in lab.items():
        if p["status"] == "missing":
            cv2.putText(img, f"{k}: not in frame", (30, 140 + 30 * L.WHO.index(k)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COL[k], 2); continue
        c = (int(p["x"]), int(p["y"]))
        cv2.circle(img, c, 14, COL[k], -1 if p["status"] == "visible" else 3, cv2.LINE_AA)
        cv2.putText(img, k + ("?" if p["status"] == "occluded" else ""), (c[0] + 18, c[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COL[k], 3)
    for b in boxes or []:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (200, 200, 200), 1)
    win = next((w for w in windows if w["start"] <= idx <= w["end"]), None)
    shots = shots or {"hits": [], "rallies": [], "lets": []}
    hit = [h for h in shots["hits"] if h["frame_index"] == idx]
    for h in shots["hits"]:
        if h["frame_index"] == idx and h["click"]: cv2.drawMarker(img, (int(h["click"]["x"]), int(h["click"]["y"])), (0, 255, 0), cv2.MARKER_STAR, 34, 3)
    lines = [f"frame {idx}  t={t:.3f}s   A:{'Y' if 'A' in lab else '-'} B:{'Y' if 'B' in lab else '-'}   labelled frames: {len(data['frames'])}   hits: {len(data['hits'])}",
             f"overlap window: {win['id']} ({win['start']}-{win['end']})" if win else "outside overlap windows",
             f"click mode: {'OCCLUDED (estimate)' if occluded_mode else 'visible'}" + ("   >>> press a / b / x to finish HIT <<<" if hit_pending else "")]
    if hover is not None:   # crosshair at the cursor, drawn from the SAME mapping as clicks: it must sit under the mouse
        hx, hy = int(round(hover[0])), int(round(hover[1]))
        cv2.line(img, (hx - 12, hy), (hx + 12, hy), (0, 255, 0), 1); cv2.line(img, (hx, hy - 12), (hx, hy + 12), (0, 255, 0), 1)
        lines.append(f"cursor = original pixel ({hover[0]:.1f}, {hover[1]:.1f})")
    cv2.rectangle(img, (0, 0), (img.shape[1], 110), (0, 0, 0), -1)
    for j, s in enumerate(lines): cv2.putText(img, s, (14, 32 + 30 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255) if j != 2 else (0, 200, 255), 2)
    if hit: cv2.putText(img, "HIT" + (" (cannot see)" if hit[0]["cannot_see"] else ""), (img.shape[1] - 420, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
    for r in shots["rallies"]:
        if r["start_frame"] == idx: cv2.putText(img, f"RALLY START, server {r['server']}", (img.shape[1] - 640, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 3)
    if any(x["frame_index"] == idx for x in shots["lets"]): cv2.putText(img, "LET", (img.shape[1] - 200, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 200, 255), 3)
    if show_help:
        cv2.rectangle(img, (20, 130), (1000, 130 + 34 * len(HELP) + 20), (0, 0, 0), -1)
        for j, s in enumerate(HELP): cv2.putText(img, s, (34, 165 + 34 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return img

def make_mouse_handler(dm: DisplayMap, data, st, times, labels_path, shots=None, shots_path=None):
    """The one place a click becomes a saved pixel. ``hover`` is stored in ORIGINAL pixels too."""
    def on_mouse(ev, x, y, flags, _):
        ox, oy = dm.to_original(x, y)
        if ev == cv2.EVENT_MOUSEMOVE: st["hover"] = (ox, oy); return
        if ev not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN): return
        if st.get("hit") and shots is not None and ev == cv2.EVENT_LBUTTONDOWN:    # hit: this click marks the swinging player
            SL.add_hit(shots, st["i"], times[st["i"]], (ox, oy)); SL.save(shots, shots_path); st["hit"] = False; return
        who = "A" if ev == cv2.EVENT_LBUTTONDOWN else "B"
        L.set_point(data, st["i"], times[st["i"]], who, ox, oy, "occluded" if st["occ"] else "visible"); L.save(data, labels_path)
    return on_mouse

def read_windows(overlaps_csv, margin, n_frames):
    if not overlaps_csv or not Path(overlaps_csv).is_file(): return []
    return [{"id": int(r["segment_id"]), "start": max(0, int(r["start_frame"]) - margin), "end": min(n_frames - 1, int(r["end_frame"]) + margin)}
            for r in csv.DictReader(open(overlaps_csv))]

def run(video, clip_id, timeline_csv, labels_path, cache_dir, overlaps_csv=None, margin=15, a_desc="player A", b_desc="player B", detections_csv=None):
    times = [float(r["timestamp_s"]) for r in csv.DictReader(open(timeline_csv))]; n = len(times)
    with VideoSource(video) as s: W, H = s.header.width, s.header.height
    build_cache(video, cache_dir, n)
    data = L.load(labels_path) if Path(labels_path).is_file() else L.new_file(clip_id, W, H, a_desc, b_desc)
    windows = read_windows(overlaps_csv, margin, n)
    shots_path = Path(labels_path).with_name(f"{clip_id}.shot_labels.json")
    shots = SL.load(shots_path) if shots_path.is_file() else SL.new_file(clip_id, W, H)
    det = None
    if detections_csv and Path(detections_csv).is_file():
        import pandas as pd; det = pd.read_csv(detections_csv); det = det[(det.y2 - det.y1) >= 200]
    name = f"identity labels - {clip_id}"
    dm = open_window(name, W, H)
    st = {"i": windows[0]["start"] if windows else 0, "occ": False, "help": True, "boxes": False, "hit": False, "rally": False, "sync": False, "hover": None}

    def goto(i):
        st["i"] = int(min(max(i, 0), n - 1)); st["sync"] = True; cv2.setTrackbarPos("frame", name, st["i"]); st["sync"] = False
    def on_bar(v):
        if not st["sync"]: st["i"] = v
    cv2.createTrackbar("frame", name, st["i"], n - 1, on_bar)
    cv2.setMouseCallback(name, make_mouse_handler(dm, data, st, times, labels_path, shots, shots_path))

    while True:
        i = st["i"]; fr = cv2.imread(str(Path(cache_dir) / f"{i:06d}.jpg"))
        boxes = det[det.frame == i][["x1", "y1", "x2", "y2"]].values.tolist() if (det is not None and st["boxes"]) else None
        img = render(fr, i, times[i], data, windows, st["occ"], st["help"], boxes, 1.0, st["hit"] or st["rally"], st["hover"], shots)
        cv2.imshow(name, dm.resize(img))
        if not st.get("placed"):
            place_window(name); st["placed"] = True
            if not window_fits(name): print("WARNING: the labelling window does not fit on your screen; part of the image may be unreachable.")
        k = cv2.waitKeyEx(30)
        if k == -1: continue
        ch = chr(k) if 0 <= k < 128 else ""
        if st["rally"]:                                   # r was pressed: a / b = who serves
            if ch in ("a", "b"): SL.add_rally(shots, i, times[i], ch.upper()); SL.save(shots, shots_path)
            st["rally"] = False; continue
        if st["hit"] and ch:                              # h was pressed: any key other than a click cancels
            st["hit"] = False; continue
        if ch in (",",) or k == 2424832: goto(i - 1)
        elif ch == "." or k == 2555904: goto(i + 1)
        elif ch == "[": goto(i - 5)
        elif ch == "]": goto(i + 5)
        elif ch == "-": goto(i - 30)
        elif ch == "=": goto(i + 30)
        elif ch == "0": goto(0)
        elif ch == "n":
            nxt = [w for w in windows if w["start"] > i]; goto(nxt[0]["start"] if nxt else i)
        elif ch == "p":
            cur = next((w for w in windows if w["start"] <= i <= w["end"]), None)
            prv = [w for w in windows if w["start"] < (cur["start"] if cur else i)]; goto(prv[-1]["start"] if prv else i)
        elif ch == "o": st["occ"] = not st["occ"]
        elif ch in ("1", "2"): L.set_point(data, i, times[i], "A" if ch == "1" else "B", status="missing"); L.save(data, labels_path)
        elif ch == "u": L.clear_frame(data, i); L.save(data, labels_path)
        elif ch == "k":
            pr = L.nearest_prior(data, i)
            if pr:
                for w in L.WHO:
                    if pr.get(w): L.set_point(data, i, times[i], w, pr[w]["x"], pr[w]["y"], pr[w]["status"]); 
                L.save(data, labels_path)
        elif ch == "h": st["hit"] = True                  # next LEFT click = the swinging player
        elif ch == "c": SL.add_hit(shots, i, times[i], None); SL.save(shots, shots_path)    # hit, cannot see who swung
        elif ch == "r": st["rally"] = True
        elif ch == "l": SL.add_let(shots, i, times[i]); SL.save(shots, shots_path)
        elif ch == "H": SL.remove_at(shots, i); SL.save(shots, shots_path)
        elif ch == "b": st["boxes"] = not st["boxes"]
        elif ch == "?": st["help"] = not st["help"]
        elif ch == "s": L.save(data, labels_path)
        elif ch == "q": L.save(data, labels_path); break
    cv2.destroyAllWindows()
