# Brief for every method agent (people tracking only: no ball, no racket)

Read first: claude_docs/Squash Sensei people tracking methods.md (your method's section + the global rules), configs/people.yaml,
src/squash_sensei/people/shared.py (cache format, player rule, overlap definition, output writer) and people/scoring.py.

Hard rules
- Work ONLY inside your own folder methods/<your folder>/ (code, config copy of your block, output/<clip_id>/people_tracks.csv, overlay videos, notes.md).
  Do not edit shared.py, scoring.py, people.yaml (ask the lead to change shared things; put your thresholds in YOUR block `method_X` of people.yaml ONLY if the lead allows; otherwise a methods/<you>/config.yaml that the lead merges).
- Read only the cache (outputs/<clip>/cache/detections.csv, poses.npz) via people.shared.load_clip / player_frames / find_overlaps. Never run a detector or pose model.
- NEVER read data/annotations/*identity_labels.json (only people/scoring.py does). Method C may read data/annotations/*.shot_labels.json.
- Never fill, smooth or interpolate a missing player or joint. A player not found = state "missing", no det_id.
- If a library cannot do what the methods doc says, STOP and report it. Do not substitute another approach.
- Output format = shared.write_tracks (clip_id,frame,player,det_id,floor_x,floor_y,state,confidence), A and B each present every frame of the clip's valid range.
- Record library versions, run time, and every decision in methods/<you>/notes.md. Report failures with frame numbers.
- Overlay video per method: A red, B blue, label + state, original pixel coordinates; do not alter the source video; do not commit/redistribute frames.
- Clips: recording_2026-12-24_141318 (tune here only), then 141504 and 140400 UNCHANGED. Cache for 141504 exists now; 141318 and 140400 caches are still being built, so develop on 141504 mechanics, tune on 141318 once outputs/recording_2026-12-24_141318/cache/cache_meta.json exists.
  Court corners for 141318/140400 are PROPOSED, not yet user-confirmed (load_clip raises PermissionError; run with allow-unconfirmed only for development and say so in notes).
- Add tests under tests/ for your pure logic (synthetic data). Run `python -m pytest -q` before reporting.
Report back: files created, what ran on which clips, run time, failures with frame numbers, anything you were unsure about.
