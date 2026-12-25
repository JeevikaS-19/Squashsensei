# Squash Sensei: current plan, input and tracking

## What this stage answers

How much can we reliably get out of a squash clip, and in what format do we keep it? Clips come from YouTube for now.

Out of scope for this stage: technique scoring, fatigue, imitation learning, RL, any app or backend.

## Clips

Start with 5 to 10 short rallies (10 to 30 seconds each), trimmed so there are no replays or camera cuts.

| Type | Why |
| --- | --- |
| Solo drill, one player | Easiest case, tests pose on its own |
| Pro match, high back camera | Tests two players crossing and the ball |
| Amateur footage, low or side view | Closest to the phone setup you want later |
| Different court colours and ball colours | Shows where the ball gets lost |

For each clip, log the link, resolution, frames per second and camera position. Use the clips for your own research and don’t republish the frames without permission.

## Body joints

Use RTMPose with the 26-point Halpe layout (available through [rtmlib](https://github.com/Tau-J/rtmlib)). The usual 17-point COCO layout stops at the ankles, and squash footwork needs heels and toes.

| Joints | Points | What they are for | What to expect |
| --- | --- | --- | --- |
| Shoulders, hips | 4 | Body rotation, scale reference | Usually stable |
| Elbows, wrists | 4 | Swing path, elbow drop | Blurs and hides during the swing |
| Knees, ankles | 4 | Lunge depth, split step | Good unless players overlap |
| Heels, big toes, small toes | 6 | Foot direction, front foot on the shot | Small in the image, test this |
| Head, neck, mid-hip | 3 | Balance, head position | Usually stable |
| Nose, eyes, ears | 5 | Where the player is looking | Low value from behind |

The last column is what I expect, not something measured. Your clips decide it.

Not covered by body pose: racket, grip and wrist rotation. Hand keypoints exist in 133-point whole-body models, but hands are likely too small at full-court distance.

## Ball, court and racket

| Item | First attempt | Saved per frame | Priority |
| --- | --- | --- | --- |
| Players | YOLO person detector with ByteTrack or BoT-SORT | Box, player ID, confidence | 1 |
| Court | Click the court line corners once per clip, then homography | Feet position on the floor in metres | 2 |
| Ball | Pretrained TrackNet, which reads several consecutive frames | x, y, visible or not, confidence | 3 |
| Racket | Nothing yet, just note how often it is visible | None | Later |

The homography only holds for points on the floor. It cannot place an airborne ball or a raised wrist.

Expect the ball to be the weak part. SquashSight used a tennis-trained TrackNet on squash and [reported ball recall of 0.45 to 0.48 on fast frames](https://www.mdpi.com/2504-2289/10/11/369). Measure yours before deciding whether to fine-tune.

## Saved data format

Pose runs once and is saved two ways. The graph is built from the coordinates, so the two can never disagree.

**A. Raw coordinates** (Parquet, one row per joint per frame per player):

```csv
video_id,frame,timestamp,player_id,joint,x_px,y_px,confidence,status
clip01,120,4.000,1,right_wrist,812.4,433.1,0.71,detected
clip01,120,4.000,1,right_heel,,,0.12,missing
```

**B. Pose graph over frames** (NumPy array plus an edge list):

- Array shape (C, T, V, M): 3 channels (x, y, confidence), T frames, V = 26 joints, M = 2 players.
- Spatial edges are bones, for example right shoulder to right elbow.
- Temporal edges join the same joint in neighbouring frames.
- Coordinates are centred on the mid-hip and divided by torso length, so player size and distance matter less.
- A mask of the same length marks missing joints, so a gap is never read as a real zero.

Keep the pixel values in A untouched. Normalising happens only when building B.

## Steps and checks

- [ ] Collect the clips and fill in the clip log
- [ ] Load video and extract frames with their timestamps
- [ ] Detect and track players; count ID switches per clip
- [ ] Run pose; draw the skeleton back onto the video
- [ ] Report, per joint, the share of frames above the confidence threshold
- [ ] Hand-label joints on 100 frames and measure the pixel error
- [ ] Save format A, then build format B from it and check they match
- [ ] Click court corners and plot the foot positions on a top-down court
- [ ] Measure the ball’s size in pixels, then run TrackNet and record precision and recall

The stage is done when you can say, for each joint and for the ball, how often it can be trusted and in which camera view. That table is also the first result for the paper.
