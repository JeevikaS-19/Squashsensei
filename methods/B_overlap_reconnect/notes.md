# Method B notes (cut at overlaps, reconnect afterwards)

Versions: Python 3.14.3, numpy/opencv as in run_meta.json (per clip). Pose/detector versions: see outputs/<clip>/cache/cache_meta.json (ultralytics 8.4.254, rtmlib 0.0.16, onnxruntime 1.31.1).
Files: method_b.py (pure logic), run_method_b.py, config.yaml (block `method_B`, for the lead to merge), tests/test_method_b.py (9 synthetic tests incl. straight, swap/cross, bounce, uncertain), output/<clip>/{people_tracks.csv,overlay_method_b.mp4,run_meta.json}.

## Decisions
- Own tracker: inside a clean run, local ids 0/1 by floor position + box height continuity on shared.player_frames candidates. Nothing imported from method A.
- Cuts: shared.find_overlaps ranges, plus clean runs shorter than 10 frames (too short to anchor) are treated as part of the overlap.
- A/B naming: at the first clean run, lower floor_x = A (no identity labels read). The user's A may be the other person; scoring must map this.
- "straight" = post-overlap local track j continues pre local j, where post local ids are first ordered by nearest floor position to the pre-overlap end. "swap" = the other pairing. So swap means the players are better explained as having crossed.
- Motion cost: linear fit of last 8 clean frames gives position and velocity (speed capped 5 m/s); prediction across the gap; distance to mean of first 3 post frames, /2 m, capped at 2; weighted by 1/(1+gap_s/1.0 s) so it is trusted less as the overlap lasts longer.
- Colour cost: HSV 8x4x4 histogram of the torso (rectangle of shoulder 5,6 and hip 11,12 joints, joint score >= 0.3, shrunk 15%); pooled over 8 frames each side; Bhattacharyya distance. FALLBACK when joints are missing: upper-middle of the box (x 25-75%, y 20-50%). Counts per clip are in run_meta.json (torso_source_counts).
- Choice = cheaper total (motion + colour, weights 1/1). If |difference| <= 10% of the larger total: state=uncertain after the overlap.
- Uncertain persists to the end of the next clean run, and carries through further overlaps, unless "reconnection evidence" appears: >= 45 overlap-free frames after the overlap and a colour-only re-check over that long window favours the chosen hypothesis by > 10%; then tracked again from that frame. (My interpretation of the doc's wording; not specified exactly.)
- Inside an overlap: first half of the zone is chained forward from the pre-overlap positions, second half backward from the post positions. A detection is kept only if within 1.0 m of a track's last position and the alternative costs >= 1.5x more; otherwise that player is missing (no det_id). Nothing is interpolated.
- confidence = detection confidence (halved when uncertain). Not a calibrated probability.
- Nothing tuned (doc starting values).

## Results
### recording_2026-12-24_141504 (confirmed court), 32 s incl. overlay
15 overlaps, 16 clean runs. Decisions: 10 swap, 5 straight, 0 uncertain (colour distance ~0.4-0.5 same person vs ~0.9-1.0 different person here, so colour was decisive). Rows: 1689 tracked, 0 uncertain, 81 missing. All 81 missing rows are inside overlap ranges (frames 38-840 range, none outside overlaps). Torso source: 1723 joints, 14 box fallback.
Overlaps (start-end) and choice: 26-54 swap, 75-85 swap, 130-150 swap, 175-185 straight, 211-221 swap, 250-263 swap, 326-336 straight, 390-408 swap, 465-475 straight, 531-549 swap, 587-599 swap, 639-655 swap, 680-692 swap, 788-798 straight, 830-844 straight.
Correctness is NOT known (scoring not run by me; identity labels not read). 10/15 swaps is high and worth checking against labels; colour alone is known to be weak with backs to camera.

### 141318 / 140400
See the lead's report: caches did not exist when I finished; run `python methods/B_overlap_reconnect/run_method_b.py <clip> --allow-unconfirmed` (their court corners are proposed, not confirmed; development only).
