"""Usage: python methods/B_overlap_reconnect/run_method_b.py <clip_id> [--allow-unconfirmed]
Reads only the cache (+ the source video for torso colours and the overlay). Never reads identity labels."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from squash_sensei.people import shared
import method_b as mb


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("clip_id"); ap.add_argument("--allow-unconfirmed", action="store_true")
    ap.add_argument("--no-video", action="store_true"); args = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())["method_B"]
    clip = shared.load_clip(args.clip_id, allow_unconfirmed=args.allow_unconfirmed)
    log = []; pf = shared.player_frames(clip, log); ov = shared.find_overlaps(clip, pf)
    fr = clip.frame_range
    # torso histograms for every candidate (one sequential pass over the source video; the video is only read, never altered)
    hists, src_count = {}, {"joints": 0, "box_fallback": 0}
    need = {f: c for f, c in pf.items() if c}
    cap = cv2.VideoCapture(str(clip.video)); f = 0
    while f <= fr[1]:
        ok, img = cap.read()
        if not ok: break
        for c in need.get(f, []):
            kp = clip.kpts.get(c.det_id); sc = clip.kscores.get(c.det_id)
            box, src = mb.torso_box(c, kp, sc, cfg["colour"]); src_count[src] += 1
            hists[(f, c.det_id)] = mb.hsv_hist(img, box, cfg["colour"])
        f += 1
    cap.release()
    hist_fn = lambda frame, cand: hists.get((frame, cand.det_id))
    rows, info = mb.run_method_b(pf, ov, clip.times, hist_fn, cfg, args.clip_id, fr)
    outdir = HERE / "output" / args.clip_id; outdir.mkdir(parents=True, exist_ok=True)
    shared.write_tracks(rows, outdir / "people_tracks.csv")
    states = {s: sum(1 for r in rows if r["state"] == s) for s in shared.STATES}
    meta = {"clip_id": args.clip_id, "court_status": clip.court_status, "allow_unconfirmed": args.allow_unconfirmed,
            "n_overlaps_shared": len(ov), "overlaps": ov, "n_limit_to_two_logs": len(log), "torso_source_counts": src_count,
            "states": states, "info": info, "config": cfg,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__}}
    rows_by = {}
    # overlay
    if not args.no_video:
        cap = cv2.VideoCapture(str(clip.video)); w = int(cap.get(3)); h = int(cap.get(4)); fps = cap.get(5) or 30.0
        vw = cv2.VideoWriter(str(outdir / "overlay_method_b.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        col = {"A": (0, 0, 255), "B": (255, 0, 0)}   # BGR: A red, B blue
        by = {(r["frame"], r["player"]): r for r in rows}
        det = clip.det.set_index("det_id")
        in_ov = set(); [in_ov.update(range(o["start_frame"], o["end_frame"] + 1)) for o in ov]
        f = 0
        while f <= fr[1]:
            ok, img = cap.read()
            if not ok: break
            for lab in ("A", "B"):
                r = by[(f, lab)]
                if r["state"] == "missing": continue
                d = det.loc[r["det_id"]]; p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
                cv2.rectangle(img, p1, p2, col[lab], 1 if r["state"] == "uncertain" else 3)
                cv2.putText(img, f"B:{lab} {r['state']}", (p1[0], max(15, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col[lab], 2)
            miss = [l for l in ("A", "B") if by[(f, l)]["state"] == "missing"]
            cv2.putText(img, f"Method B  frame {f}" + ("  OVERLAP" if f in in_ov else "") + (f"  missing:{','.join(miss)}" if miss else ""), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            vw.write(img); f += 1
        cap.release(); vw.release()
    meta["run_seconds"] = round(time.time() - t0, 1)
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({"clip": args.clip_id, "court_status": clip.court_status, "overlaps": len(ov), "segments": info["n_segments"], "states": states,
                      "torso_source": src_count, "decisions": [(d["overlap_start"], d["overlap_end"], d["choice"], d["uncertain"], d["state_after"]) for d in info["decisions"]],
                      "seconds": meta["run_seconds"]}, default=str))


if __name__ == "__main__":
    main()
