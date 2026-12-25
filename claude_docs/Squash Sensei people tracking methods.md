# Squash Sensei: people tracking methods

Dec 24, 2026 · @Jeev

## Rules for Claude Code

Build only people tracking: who the two players are and which one is A or B. No ball, racket, swing classification or coaching.

1. Build in the order given at the end. Stop after each step, show the result, and wait for Jeev’s go-ahead.
2. All four methods use the same clips, cached detections, court corners, output format and scoring.
3. If anything here is unclear, or a library cannot do what is written, stop and ask. Do not substitute another model or method.
4. Do not fill in, smooth or interpolate hidden joints. Mark them missing.
5. Never read the answer labels inside a method. Only the scoring script reads them.
6. Put every threshold in one config file. The numbers here are starting guesses, not tested values.
7. Record library and model versions, and log each decision in DECISIONS.md.
8. Report failures as they are, with frame numbers. A bad result is a useful result.

## Shared setup: what every method uses

**Clips.** Use all of 141504. Use 140400 only before its cut at frame 848, and 141318 only before its cut at frame 793.

**Court.** Jeev clicks the floor corners once per clip and confirms them on a drawn overlay. Compute a homography to a court 6.4 m wide and 9.75 m long.

**Detection and pose.** Run the person detector, then RTMPose Halpe-26 on each box, once per clip. Save the results. Every method reads this cache and never re-detects.

**Who is a player.**

1. Take the foot points (ankles, heels, toes) and project them to the floor.
2. Keep a person if at least one foot point is inside the court, with a 0.3 m margin. One foot is enough because a lunge or jump lifts the other.
3. If the feet are hidden, use the bottom centre of the box.
4. Allow at most two players per frame. If more qualify, keep the two that best continue the previous positions and box sizes, and log the frame.

A foot in the air projects to the wrong floor position, so floor positions are approximate.

**Output, same for every method.** One row per frame per player:

| Column | Meaning |
| --- | --- |
| clip\_id, frame | Where the row comes from |
| player | A or B |
| det\_id | Which cached detection, empty if none |
| floor\_x, floor\_y | Position on court in metres |
| state | tracked, uncertain or missing |
| confidence | 0 to 1 |

Joint states stay separate: detected, estimated or missing. Player A is the same person for the whole clip. Jeev says who A is at the first frame.

## Hand labels

**Finding overlaps.** A frame counts as overlap if the two player boxes share more than 0.1 IoU (intersection over union), or only one of the two players is detected. Merge overlap runs less than 5 frames apart. Jeev checks the list and fixes it.

Claude Code builds a small labelling tool. Jeev records:

| Label | What Jeev marks | Who may read it |
| --- | --- | --- |
| Identity | A or B for each detection just before, during and after each overlap, or “cannot tell” | Scoring only |
| Hits | Frame of each hit, and a click on the box that is swinging, or “cannot see” | Method C |
| Rallies | Start of each rally and any let | Method C |
| Server | A or B for the first hit of each rally | Method C |

The hit label says which box swung, never whether it was A or B. That is what method C has to work out. The server is the one exception, because the count needs a starting point.

## Method A: BoT-SORT with appearance (baseline)

**Idea.** Use an existing tracker as it is.

1. Feed the cached detections to the Ultralytics BoT-SORT tracker. Do not call it through a default `model.track()`, which may run a different tracker.
2. Set `with_reid: True` in `botsort.yaml`, since appearance matching is off by default. Save the config used.
3. The first two track IDs on court become A and B.
4. When a new ID appears, give it to the player whose ID vanished. If both vanished, give it to whoever was last seen nearest.

Do not add court logic, shot order or manual fixes. Expected failure: IDs swap or fragment during long clumps.

## Method B: cut at overlaps, reconnect afterwards

**Idea.** Do not trust identity through a clump. Decide it again when the players separate, using the whole clip.

1. Track as in A, then cut every track at the start and end of each overlap, giving clean segments.
2. For each overlap there are two choices: identities pass straight through, or they swap.
3. Motion cost: predict each player’s floor position from their velocity before the overlap, and measure the distance to where each segment reappears. Trust this less as the overlap gets longer.
4. Colour cost: compare torso colour histograms (the area between shoulders and hips) from clean frames before and after.
5. Add the two costs and pick the cheaper choice. If the two choices score within 10% of each other, mark the segments uncertain.

Inside the overlap, keep a detection only if it can be assigned clearly. Otherwise mark it missing or uncertain. Expected failure: long overlaps with similar clothing.

## Method C: B plus shot order

**Idea.** In a rally the players hit alternately, so the order says who should be swinging.

1. Start from B’s segments and costs.
2. In each rally, hit 1 belongs to the server, hit 2 to the other player, and so on.
3. Each hit with a clicked box says which player that segment should be.
4. Choose straight or swapped for all overlaps in the rally together (dynamic programming), adding a penalty for every hit that breaks alternation.
5. Keep it a penalty, not a hard rule, so one wrong or missed hit cannot force the whole rally.
6. Restart the count at each new rally or let.

A hit marked “cannot see” still counts in the order but constrains no box. Do not build a hit detector. Hits are hand-marked, so this measures the best case.

## Method D: SAM 2 silhouette tracking

**Idea.** Follow each player’s shape pixel by pixel instead of a box.

1. Run SAM 2.1 (video predictor) on a Colab GPU.
2. At the first clean frame, give one box for A and one for B with `add_new_points_or_box`.
3. Run `propagate_in_video`. No further clicks or corrections.
4. Give each cached detection to the player whose mask contains most of its joints.
5. SAM 2 follows each object separately, so both masks can drift onto one person. If the two masks mostly coincide, mark both uncertain.

Record GPU memory and run time. Expected failure: masks merging or jumping in long clumps.

## Scoring

Adjust settings on 141318 only. Then run 141504 and 140400 without changing anything.

Report for each method and clip, as counts:

- Overlaps ending with the right identities, swapped identities, or uncertain. A swap is worse than uncertain.
- Frames with the right identity, outside and inside overlaps.
- Frames where a player is missing.
- The longest overlap each method got right.
- Run time.

Also save an overlay video per method, with A and B coloured and labelled. Three short clips are enough to find problems, not to prove which method is best.

## Build order

- [ ] 0\. Court corners and overlay, detection and pose cache, overlap list
- [ ] 1\. Labelling tool, then Jeev labels
- [ ] 2\. Scoring script, tested on a few made-up rows
- [ ] 3\. Method A
- [ ] 4\. Method B
- [ ] 5\. Method C
- [ ] 6\. Method D
- [ ] 7\. One comparison table and a list of failure frames

## Prior work to cite

- [GTA](https://arxiv.org/pdf/2411.08216) already splits and reconnects track segments using appearance, so method B is not new by itself.
- [SAM 2](https://arxiv.org/pdf/2408.00714) is the basis of method D.
- [Smashers](https://github.com/dakshinsiva/smashers) already tracks two squash players from one fixed camera.

A quick search, not a full review, found no squash tracker using shot order to keep identity. Check this properly before claiming method C as new.
