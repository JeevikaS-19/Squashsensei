"""Run Method D (SAM 2.1 video predictor) on one clip, reading only the cached detections/poses.

  python run_method_d.py --clip recording_2026-12-24_141504 --checkpoint sam2.1_hiera_tiny.pt --model-cfg configs/sam2.1/sam2.1_hiera_t.yaml \
        [--device cuda] [--max-frames 8] [--frames-dir DIR] [--overlay] [--allow-unconfirmed]

Uses the OFFICIAL `sam2` package: build_sam2_video_predictor, add_new_points_or_box (box prompt for A and B on the first clean frame),
propagate_in_video (forward, then reverse for frames before the prompt frame). No further clicks, no other tracker.
With --max-frames only that many frames after the first clean frame are run (timing test); output then goes to
people_tracks_partial.csv and is NOT a valid full-clip result.
"""
import argparse, json, platform, sys, time
from pathlib import Path
import cv2, numpy as np
T_START = time.time()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from squash_sensei.people import shared as sh
import method_d as md


def load_cfg(path):
    import yaml
    y = yaml.safe_load(Path(path).read_text())
    return {**md.DEFAULTS, **y["method_D"]}, (y.get("a_rule") or {})


def write_frames(video, lo, hi, out_dir):
    """JPEGs named 000000.jpg.. for frames lo..hi (index = frame - lo). Temporary working copy of the user's video; do not commit."""
    import shutil; out_dir = Path(out_dir)
    if out_dir.exists(): shutil.rmtree(out_dir)      # stale frames from an earlier run would change the frame count
    out_dir.mkdir(parents=True)
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, lo); n = 0
    for f in range(lo, hi + 1):
        ok, im = cap.read()
        if not ok: raise RuntimeError(f"video ended at frame {f}")
        cv2.imwrite(str(out_dir / f"{f - lo:06d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
    cap.release(); return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True); ap.add_argument("--checkpoint", required=True); ap.add_argument("--model-cfg", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--max-frames", type=int, default=0); ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--overlay", action="store_true"); ap.add_argument("--allow-unconfirmed", action="store_true")
    ap.add_argument("--root", default=str(ROOT)); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p, a_rules = load_cfg(a.config)
    a_rule = a_rules.get(a.clip)
    if a_rule not in ("left", "right"):
        raise SystemExit(f"a_rule for {a.clip} is not set in {a.config} (got {a_rule!r}). Set it to 'left' or 'right' (who is A at the first clean frame). Refusing to run.")
    p["a_rule"] = a_rule
    try: import resource
    except ImportError: resource = None
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    clip = sh.load_clip(a.clip, root=a.root, allow_unconfirmed=a.allow_unconfirmed)
    lo_all, hi_all = clip.frame_range
    pf = sh.player_frames(clip)
    pick = md.first_clean_frame(pf, p["first_frame_max_iou"])
    if pick is None: raise SystemExit("no frame with two candidates and IoU 0: Method D has no clean start frame. Stopping, nothing substituted.")
    f0, cands0 = pick; cA, cB = md.pick_A_B(cands0, p["a_rule"])
    partial = a.max_frames > 0
    lo, hi = (f0, min(hi_all, f0 + a.max_frames - 1)) if partial else (lo_all, hi_all)
    print(f"first clean frame {f0}: A=det {cA.det_id} box {cA.box}, B=det {cB.det_id} box {cB.box}; running frames {lo}..{hi}", flush=True)

    fdir = Path(a.frames_dir or (HERE / "work_frames" / a.clip))
    t = time.time(); write_frames(clip.video, lo, hi, fdir); t_extract = time.time() - t

    dev = torch.device(a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
    t = time.time(); pred = build_sam2_video_predictor(a.model_cfg, a.checkpoint, device=dev); t_load = time.time() - t
    t = time.time()
    state = pred.init_state(video_path=str(fdir), offload_video_to_cpu=True, offload_state_to_cpu=(dev.type == "cuda"))
    t_init = time.time() - t
    i0 = f0 - lo
    for oid, c in ((1, cA), (2, cB)):
        pred.add_new_points_or_box(state, frame_idx=i0, obj_id=oid, box=md.box_to_xyxy(c.box))

    kp = lambda d: clip.kpts.get(d); ks = lambda d: clip.kscores.get(d)
    rows, infos, overlay_w = {}, {}, None
    if a.overlay:
        outdir0 = Path(a.out or HERE / "output" / a.clip); outdir0.mkdir(parents=True, exist_ok=True)
        h0, w0 = state["video_height"], state["video_width"]
        overlay_w = cv2.VideoWriter(str(outdir0 / ("overlay_partial.mp4" if partial else "overlay.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w0, h0))
        overlay_frames = {}

    def handle(idx, obj_ids, logits):
        f = lo + idx
        if f in rows: return
        m = {}
        for oid, lg in zip(obj_ids, logits):
            m["A" if oid == 1 else "B"] = (lg[0] > 0).cpu().numpy()
        res, info = md.assign_frame(m, pf.get(f, []), kp, ks, p)
        rows[f] = md.rows_for_frame(a.clip, f, res); infos[f] = {**info, **{f"{k}_how": res[k]["how"] for k in res}}
        if overlay_w is not None:
            overlay_frames[f] = ({k: np.packbits(v) for k, v in m.items()}, res)

    times = []
    t_prop = time.time()
    with torch.inference_mode():
        last = time.time()
        for idx, obj_ids, logits in pred.propagate_in_video(state, start_frame_idx=i0):
            handle(idx, obj_ids, logits); now = time.time(); times.append(now - last); last = now
            if partial: print(f"frame {lo + idx}: {times[-1]:.1f}s", flush=True)
        if i0 > lo:
            for idx, obj_ids, logits in pred.propagate_in_video(state, start_frame_idx=i0, reverse=True):
                handle(idx, obj_ids, logits)
    t_prop = time.time() - t_prop
    n = len(rows)
    meta = dict(clip=a.clip, device=str(dev), frames_run=n, first_clean_frame=f0, partial=partial, t_extract_s=t_extract, t_model_load_s=t_load,
                t_init_state_s=t_init, t_propagate_s=t_prop, s_per_frame_propagate=t_prop / max(n, 1),
                cuda_peak_alloc_mb=(torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None),
                torch=torch.__version__, platform=platform.platform(), checkpoint=Path(a.checkpoint).name, model_cfg=a.model_cfg,
                allow_unconfirmed=a.allow_unconfirmed, court_status=clip.court_status, a_rule=a_rule,
                peak_ram_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 if (resource and sys.platform.startswith('linux')) else None,
                gpu=(torch.cuda.get_device_name(0) if dev.type == 'cuda' else None), total_runtime_s=time.time() - T_START, config=p)
    try:
        import sam2; meta["sam2_file"] = sam2.__file__
        from importlib.metadata import version; meta["sam2_version"] = version("sam2")
    except Exception: pass
    outdir = Path(a.out or HERE / "output" / a.clip); outdir.mkdir(parents=True, exist_ok=True)
    allrows = [r for f in sorted(rows) for r in rows[f]]
    if not partial:
        missing_frames = [f for f in range(lo_all, hi_all + 1) if f not in rows]
        assert not missing_frames, f"frames without a row: {missing_frames[:10]}"
    sh.write_tracks(allrows, outdir / ("people_tracks_partial.csv" if partial else "people_tracks.csv"))
    import pandas as pd
    pd.DataFrame([{"frame": f, **v} for f, v in sorted(infos.items())]).to_csv(outdir / "mask_diagnostics.csv", index=False)
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if overlay_w is not None:
        cap = cv2.VideoCapture(str(clip.video)); cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        for f in range(lo, hi + 1):
            ok, im = cap.read()
            if not ok or f not in overlay_frames: continue
            mp, res = overlay_frames.pop(f); m = {k: np.unpackbits(v)[: im.shape[0] * im.shape[1]].reshape(im.shape[:2]).astype(bool) for k, v in mp.items()}
            for k, col in (("A", (0, 0, 255)), ("B", (255, 0, 0))):
                im[m[k]] = (0.6 * im[m[k]] + 0.4 * np.array(col)).astype(np.uint8)
                c = res[k]["cand"]
                if c is not None:
                    x1, y1, x2, y2 = map(int, c.box); cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(im, f"{k} {res[k]['state']}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                else:
                    cv2.putText(im, f"{k} missing", (10, 30 if k == "A" else 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            overlay_w.write(im)
        overlay_w.release()
    print(json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=1, default=str))


if __name__ == "__main__":
    main()
