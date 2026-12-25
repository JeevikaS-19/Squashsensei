# Method A: BoT-SORT with appearance (baseline)

## What it is
Ultralytics 8.4.254 `BOTSORT` class called directly (not `model.track()`), fed the CACHED detections (all cached boxes, confidence >= 0.25,
as a Results-like object `method_a.Dets`). No detector or pose model is run. Config: `botsort.yaml` (ultralytics defaults except
`with_reid: True`, `model: models/yolo26n-reid.onnx`, `gmc_method: none`).

## ReID decision (lead-approved option a)
`with_reid: True` needs an encoder. `model: auto` expects detector backbone features, which the cache does not hold, so it was not usable.
Instead an external ReID encoder, `yolo26n-reid.onnx` (ultralytics assets v8.4.0, 9,873,245 bytes, sha256 8529c383...cb6455bc0bb, 512-d embedding,
onnxruntime 1.31.1 CPU), embeds crops of each cached box. Video frames are read only to crop (ultralytics ReID) . Logged in MODEL_REGISTRY.md.
GMC off (user decision), so video frames are not used for camera-motion compensation.
Tracker thresholds are ultralytics defaults: nothing tuned (no tuning on 141318 either; the first run is the reported run).

## Player assignment (method_a.Assigner)
1. Tracker runs on all cached boxes (spectators included). 2. `shared.player_frames` (court foot-point rule, max 2) picks the candidate
boxes; a candidate counts only if the tracker gave that box a track id this frame. 3. First two ids seen = A, B. 4. An unknown id goes to
the player whose id is not present this frame; if both are absent, to the player last seen nearest (floor metres). A third id while both
players are present is ignored. State is `tracked` or `missing` only; the method yields no uncertainty. Missing = no det_id, never filled.
A frame where a player's box exists but has no output track id (e.g. a not-yet-confirmed track) is therefore `missing`.
Side effect of the rule: an old id that returns is "unknown" again and is reassigned, so short ID flip-flops appear in the log (e.g. 141504
frames 216/217, 470/474, 596/598, 687/688). Full log in `output/<clip>/run_meta.json` (`assignment_log`).

## Runs
| clip | court | frames | time | track ids total | missing A / B | reassignments |
|---|---|---|---|---|---|---|
| 141504 | confirmed | 0-884 | 234 s (incl. overlay) | 38 | 17 / 30 | 12 |
| 141318 | PROPOSED, run with --allow-unconfirmed (development only) | 0-792 | 113 s | 29 | 27 / 14 | 13 |
| 140400 | NOT RUN: cache did not exist within the wait window | | | | | |

Missing frames 141504: A [79-81, 141-143, 176, 178, 213-215, 469, 473, 647-649, 838]; B [40-42, 139, 253-258, 332-333, 396-402, 538-541, 592-595, 684-686].
Missing frames 141318: A [71, 81-86, 163, 166-176, 489, 493, 509, 511-513, 569, 642]; B [212-213, 366-367, 633-639, 666-668].
No identity labels were read, so ID correctness (swaps) is NOT assessed here; reassign frames above are where identity could have changed
and should be checked by scoring. Overlays: `output/<clip>/overlay.mp4` (A red, B blue, original pixels; source video untouched; do not redistribute).

## Files
run_method_a.py, method_a.py, botsort.yaml, models/yolo26n-reid.onnx, tests/test_method_a.py (7 tests on Assigner/Dets), output/<clip>/.
Versions: ultralytics 8.4.254, onnxruntime 1.31.1, Python 3.14, CPU. Full `pytest -q`: 84 passed (before 141318 run; no code changed since).
