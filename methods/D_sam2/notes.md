# Method D notes (SAM 2.1 silhouette tracking)

## Status
- NOT run on a full clip locally. Code, tests and Colab notebook are done. CPU smoke test on 4 frames of 141504 worked.
- Needs a Kaggle GPU session (KAGGLE_STEPS.md). Kaggle notebook is untested (no access from here).

## What exists
- method_d.py: pure logic (first clean frame, A/B pick, joint vote, coincidence, states, rows). tests/test_method_d.py: 11 synthetic tests, pass.
- run_method_d.py: official `sam2` package: build_sam2_video_predictor, add_new_points_or_box (box per player on first clean frame), propagate_in_video forward, then reverse for frames before the prompt frame. No further prompts.
- kaggle_run_method_d.ipynb (replaced the Colab notebook; see KAGGLE_STEPS.md), config.yaml (thresholds, untuned guesses).

## Install / versions (local)
- `pip install sam2` fails in isolated build on Windows/py3.14 (build env tries to install torch). Worked with `--no-build-isolation --no-deps --target <scratch>` plus hydra-core 1.3.8, iopath, omegaconf, portalocker, antlr4-python3-runtime==4.9.3 (4.13 breaks omegaconf). Not installed into the main environment; scratch dir PYTHONPATH only.
- sam2 1.1.0, torch 2.16.0+cpu, ultralytics 8.4.254 (its SAM2VideoPredictor was NOT used: it has add_new_prompts(points/masks only) and no add_new_points_or_box, so it is not the doc's API).
- Checkpoint: sam2.1_hiera_tiny.pt (156 MB, dl.fbaipublicfiles.com/segment_anything_2/092824), kept in scratch, not in the project. Colab notebook uses sam2.1_hiera_base_plus.

## CPU timing (141504, frames 0..3, tiny, 15.7 GB RAM machine, others running)
- model load 3.3 s, init_state 6.6 s (4 frames), propagate 30.9 s for 4 frames = 7.7 s/frame (includes the two prompt frames).
- Extrapolated 885 frames: about 1.9 h of propagation at best with the TINY model; base_plus would be slower. Memory is the real block: init_state holds all frames as 1024x1024x3 float32 (~12 MB/frame, ~11 GB for 885) and only ~2 GB RAM was free. Chunking would reset SAM 2 memory = different method, not done.
- No GPU memory figure (no GPU). Colab run records cuda_peak_alloc_mb and times in run_meta.json.

## Decisions
- First clean frame: first frame with 2 candidates (people.shared.player_frames) and box IoU <= 0. On 141504 it is frame 0 (A det 1, B det 0 in the smoke test).
- Who is A is now per clip in config.yaml (a_rule). 141504 = left at first clean frame 0 (left box det 1 = black shirt, checked by eye on that frame). 141318/140400 are null and the script refuses to run them. Older note: rule 'left' (smaller box x-centre) as a placeholder. The doc says Jeev names A on the first frame; change `a_rule` or tell the lead. A/B identity depends on this.
- Assignment: share of a detection's joints (score >= 0.30) inside each mask; one detection per player (best 1-to-1); share < 0.30 -> player missing, no det_id. No pose / no valid joints -> box-centre-in-mask fallback (reported per frame in mask_diagnostics.csv: A_how/B_how = joints | box_centre_fallback | mask_lost | no_detection_in_mask). Joints are never filled or moved.
- Coincidence: mask IoU > 0.5 or smaller mask >80% inside the other -> both uncertain; detections still given one-to-one (min share gate dropped) and flagged uncertain. Mask < 200 px -> player missing.
- Detection ambiguous between both masks (scores within 0.2, both >= 0.30) -> uncertain.
- Frames before the prompt frame are filled by reverse propagation (A and B must have a row on every frame). Not an interpolation, but note it when the start frame is > 0.
- Only candidates from people.shared.player_frames are assigned, so a frame with no candidate gives missing.
- Smoke-test output (4 frames) all tracked, mask IoU 0; not a result. Overlay supported (--overlay), A red, B blue.
