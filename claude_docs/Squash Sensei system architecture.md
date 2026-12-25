# Squash Sensei: system architecture

## Goal

Squash Sensei turns a squash video into feedback on where a player is weak, when their performance drops, and how to improve their form. It does not predict who wins.

The tracking and analysis parts rebuild things that already exist. The intended new part is a personalised form coach that uses imitation learning and then reinforcement learning. The related work section shows how much of that has been done.

## Outputs and core idea

The player gets three things:

1. **Performance analysis:** positioning, movement, shot selection, court coverage, reachability and weaknesses.
2. **Fatigue analysis:** how performance changes through a match, against the player’s own baseline.
3. **Form correction:** swing analysis, technical weaknesses, visual corrections and personalised advice.

This is not one large model. Each component does one job and writes structured output that others reuse. The system has two halves: **perception** turns video into measurements, and **coaching** turns measurements into advice. Perception is built and tested first.

## Input and camera

- MP4 or MOV, with frame rate, resolution and timestamps.
- One fixed camera. The first blueprint assumed high behind the court. The current target is a phone on the floor or a stool behind the glass door.
- Prototype on YouTube squash footage, then test on your own recordings.
- Start with solo drills, which avoid identity confusion, then two-player matches.

One camera cannot see every joint or the ball at all times, and it cannot give full 3D. Store which joints are visible, keep confidence scores, separate detected, estimated and missing values, and never treat an inferred point as ground truth.

Before buying any hardware, measure these on real footage: ball size in pixels, ball movement between frames, player height in pixels, 60 against 120 FPS if possible, motion blur, and which joints stay visible from each angle.

## Pipeline

Dashed boxes in the figure are the new part. This is TikZ code, so compile it in Overleaf or any LaTeX editor to see it.

```tex
\documentclass[tikz,border=6pt]{standalone}
\usetikzlibrary{positioning,arrows.meta}
\begin{document}
\begin{tikzpicture}[
  box/.style={draw,rounded corners,align=center,minimum width=38mm,minimum height=9mm,font=\small},
  new/.style={box,dashed,thick},
  arr/.style={-{Stealth},thick},
  node distance=6mm and 8mm]
\node[box] (video) {Video clip};
\node[box,below=of video] (track) {Player detection\\and tracking};
\node[box,left=of track] (court) {Court calibration\\(homography)};
\node[box,right=of track] (ball) {Ball and racket\\(TrackNet, YOLO)};
\node[box,below=of track] (pose) {Pose estimation\\(RTMPose)};
\node[box,below left=of pose] (coord) {Raw coordinates};
\node[box,below right=of pose] (graph) {Pose graph over frames};
\node[box,below=20mm of pose] (feat) {Shared features\\and events};
\node[box,below left=10mm and 8mm of feat] (perf) {Performance and\\fade indicators};
\node[new,below right=10mm and 8mm of feat] (il) {Imitation learning\\(form reference)};
\node[new,below=of il] (rl) {RL personalisation\\(choose next cue)};
\node[box,below=of perf] (llm) {LLM explanation\\layer};
\node[box,below=of llm] (report) {Feedback to player};
\draw[arr] (video) -- (track);
\draw[arr] (video) -| (court);
\draw[arr] (video) -| (ball);
\draw[arr] (track) -- (pose);
\draw[arr] (pose) -| (coord);
\draw[arr] (pose) -| (graph);
\draw[arr] (coord) |- (feat);
\draw[arr] (graph) |- (feat);
\draw[arr] (court.west) -- ++(-5mm,0) |- ([yshift=2mm]feat.west);
\draw[arr] (ball.east) -- ++(5mm,0) |- ([yshift=2mm]feat.east);
\draw[arr] (feat.south) -- ++(0,-4mm) -| (perf);
\draw[arr] (feat.south) -- ++(0,-4mm) -| (il);
\draw[arr] (il) -- (rl);
\draw[arr] (perf) -- (llm);
\draw[arr] (llm) -- (report);
\draw[arr] (rl.west) -- (rl.west -| llm.east);
\end{tikzpicture}
\end{document}
```

## Stages

| Stage | Input | Method to start with | Output | When |
| --- | --- | --- | --- | --- |
| Video loading | MP4 | OpenCV, FFmpeg | Frames with timestamps | Now |
| Players | Frames | YOLO with ByteTrack or BoT-SORT | Boxes and player IDs | Now |
| Pose | Player crops | RTMPose, 26 joints | Coordinates and pose graph | Now |
| Court | Clicked line corners | Homography | Floor positions in metres | Now |
| Ball | Consecutive frames | TrackNet, gaps filled and flagged | Ball path with visibility | Now |
| Racket | Frames | Custom detector | Racket position | Later |
| Events | Ball and player tracks | Rules, then a temporal model | Hits, bounces, shot types, rallies | Later |
| Performance and fade | Features and events | Plain calculations against the player’s own baseline | Recovery time, T control, weak zones | Later |
| Form reference | Pose sequences | Imitation learning | A better version of the player’s own swing | Later |
| Personalisation | Errors and past progress | Bandit first, then RL | Which cue or drill comes next | Last |

Every saved value carries a timestamp, a confidence, a status (detected, estimated or missing) and the model version. Heavy training runs on Colab.

## Video and court

**Preprocessing.** Load the video, read FPS, size and duration, decode frames and keep the original timestamps. Do not assume a constant frame rate, because every speed depends on timing. Resize only when needed and batch frames for inference.

**Court calibration.** Click known court landmarks and compute a homography to a standard court map. Store the boundary points, the T, front, back and side limits, the matrix and a calibration confidence. Start manual and automate line detection later.

## Players and pose

**Player tracking.** Detect people with a pretrained YOLO model (RT-DETR as an alternative), link them with ByteTrack or BoT-SORT, and handle short gaps. Do one player first, then two. If IDs swap when players cross, add appearance matching such as OSNet. Train a custom detector only if the pretrained one fails on squash footage.

**Pose.** RTMPose on each player crop. The first blueprint chose MediaPipe, which stays a useful comparison.

Every joint has one of three states:

| State | Meaning |
| --- | --- |
| Detected | Reliable direct observation |
| Estimated | Filled from neighbouring frames or body structure |
| Missing | Not enough evidence |

Interpolate short gaps only. Never train a technique classifier as if an estimated joint had been seen. Single-camera pose is an estimate, so rely first on 2D joint relationships.

## Ball detection

The ball is about 40 mm across, fast and only a few pixels wide in a full-court view. TrackNet is the primary model, with a fine-tuned high-resolution YOLO detector as the baseline to compare.

- Label ball centre, box, visibility and occlusion.
- Cover different players, lighting, backgrounds, distances, rally moments and motion blur, plus frames with no ball.
- Split train and validation by video or session, never by neighbouring frames.

## Ball tracking through gaps

A Kalman filter with state (x, y, vx, vy) in the image corrects itself when the ball is seen and predicts when it is not, using real time differences.

- Each output carries position, velocity, source (detected or predicted), confidence and the count of missing frames.
- Uncertainty grows during a gap. After a long gap the track is marked lost, with no invented landing point.
- Walls, floor and racket change the ball’s direction. Progress in this order: image-plane Kalman, bounce and impact detection, physics-informed prediction, then a learned temporal model only if it measurably helps.
- Try a constant-acceleration model, EKF or particle filter only if validation justifies it.

Test by hiding known detections for 1, 3, 5, 10 and more frames, plus natural occlusions and gaps around bounces. Report error for each gap length.

## Racket and events

**Racket.** A custom YOLO detector for box, head centre, shaft direction where visible and owning player. A box alone is not enough for head speed, and fast swings will blur.

**Events.** Hits, wall contacts, floor bounces, rally starts and ends, and shot types. Start with rules on trajectories, then Random Forest or XGBoost, then LSTM, temporal CNN or Transformer once there is enough labelled data. A hit needs several signals (ball direction change, ball near racket, racket and player motion, visible contact), since walls also change direction.

Stroke type (forehand, backhand) and shot type (drive, cross-court, boast, drop, lob, serve) are separate labels.

## Shared features and storage

Downstream models read this one dataset and never reprocess the video.

| Group | Fields |
| --- | --- |
| Player | Position, velocity, acceleration, court zone, keypoints, joint angles, pose confidence |
| Ball | Position, velocity, acceleration, trajectory, detected or predicted, confidence, impacts |
| Racket | Position, orientation, movement direction, swing speed estimate |
| Events | Hit time and player, stroke type, shot type, rally boundaries, bounces |
| Session | Match, player, rally and video IDs, timestamp, calibration reference |

Use JSON for debugging, Parquet for large tables, CSV for metric exports, MP4 for annotated video, and SQLite then PostgreSQL for player records. Keep pixel and court coordinates separately.

## Performance analysis

Use plain calculations wherever possible. Use ML only for real prediction or classification problems.

| Metric | Method |
| --- | --- |
| Positioning | Court coordinates |
| Distance, speed, acceleration | Differences over elapsed time |
| Recovery time | Time from shot to return to the T |
| Court coverage and zone occupancy | Spatial totals and time per zone |
| Shot variety | Event statistics, including entropy |
| Weak zones | Repeated patterns |
| Reachability | Ball landing point and time against player movement |

Outputs are positioning, movement efficiency, heatmaps, recovery, shot distribution, weaknesses and reachability. Ball-based metrics carry confidence and missing-data warnings.

## Fade indicators

Video cannot measure fatigue directly, so call these fade indicators. Compare recovery time, average and peak speed, coverage, T occupancy, rally length and shot variety with the player’s own baseline. Start with statistics, then try XGBoost, LSTM or a temporal Transformer. Rally length and the opponent also affect these numbers, so make no physiological claim. Check against self-reports or heart rate if available.

## Pose data: coordinates and graph

One pose run is saved in two forms. Raw coordinates are a table for plots, angles, speeds and debugging. The pose graph has joints as nodes, bones as spatial edges and the same joint across frames as temporal edges. It is the input a graph model such as ST-GCN expects.

The graph holds no information that the coordinates lack. What it adds is the body’s structure, which a model can use. Comparing a model on each form would make a useful experiment for the paper.

## Imitation learning and RL layer

Imitation learning builds the reference for good form. RL then decides what to tell this particular player next.

| Part | State | Action | What teaches it |
| --- | --- | --- | --- |
| Imitation learning | The player’s pose sequence for one shot | Small joint changes toward good form | Swings from strong players |
| RL personalisation | Current errors, past cues, progress so far | One coach-approved cue or drill | Change in the player’s next sessions |

Three constraints shape this:

- Videos of professionals show poses but no coaching actions. Plain behavioural cloning of coaching decisions needs a coach to label which cue fits which error.
- A professional’s joint positions should not be copied directly. Compare angles and timing, scaled to the player’s body and handedness.
- RL needs many rounds of a player receiving a cue and trying again. Start with a simple contextual bandit on logged sessions, and only offer cues a coach has approved.

## Form correction in detail

The order is supervised learning, then behavioural cloning, then constrained personalisation with RL.

**Supervised.** Record strong players. A coach labels shot type, swing phase (ready, preparation, contact, follow-through, recovery), correct technique, errors and corrections. Inputs are keypoints, joint confidence, body proportions, racket position, shot type, phase and the time sequence. Start with XGBoost or an MLP, then LSTM or temporal CNN, and a Transformer only with enough data. Outputs are the error, joint, phase, severity and coach-approved correction.

**Reference library.** Coach-approved, organised by shot, phase, handedness and body proportions. Compare normalised movement relationships, not one professional skeleton.

**Behavioural cloning.** Learns a policy from state (player and swing context) to coaching action. It uses professional demonstrations and the player’s own history: natural movement, successful and failed attempts, past corrections and progress. Keep what already works in the player’s style.

**RL.** Introduced only after the earlier stages are validated.

| Element | Contents |
| --- | --- |
| State | Pose, swing phase, errors, skill profile, past interventions, progress |
| Action | Approved correction, drill, cue change or difficulty level |
| Reward | Technique improvement, consistency, accuracy, repeatability and retention, minus unsafe movement |

```latex
R = w_1\,\mathrm{technique} + w_2\,\mathrm{consistency} + w_3\,\mathrm{retention} - w_4\,\mathrm{unsafe}
```

**Safety.** No unrestricted online RL on real players. Go through offline evaluation, a coach-approved action space, constrained policies, controlled trials and measured long-term gains. Try contextual bandits or offline RL first.

## LLM explanation layer

Claude or another LLM receives structured results, for example recovery time, weak zone and a technique error with its phase and confidence. It writes summaries, explanations, training plans and answers to questions. It never produces measurements or presents a prediction as an observation. Each recommendation traces back to a metric, a reference or a validated coaching rule.

## Technology

These are starting candidates, to be benchmarked on squash footage.

| Task | First choice | Alternative |
| --- | --- | --- |
| Video | OpenCV, FFmpeg | PyAV |
| Player detection and tracking | YOLO, ByteTrack | RT-DETR, BoT-SORT |
| Pose | RTMPose | MediaPipe, MMPose models |
| Ball | TrackNet, Kalman filter | Custom YOLO, EKF, particle filter |
| Racket | Custom YOLO | Segmentation model |
| Events | Rules, XGBoost | LSTM, temporal CNN |
| Technique | XGBoost, MLP | LSTM, Transformer |
| Metrics and plots | NumPy, Pandas, Matplotlib | Polars, Plotly |
| Training | PyTorch, Ultralytics |  |
| API and database, later | FastAPI, SQLite | Flask, PostgreSQL |

## Compute and data

The laptop is for Claude Code, small tests, CPU inference and viewing outputs. GPU training runs on Colab.

1. Write code locally and keep it in GitHub.
2. Train in reproducible Colab notebooks with Google Drive mounted.
3. Save checkpoints, logs, dataset config, results and model metadata, because Colab runtimes are temporary and free GPUs vary.
4. Export weights with a version and test on held-out videos.

Data lives in `SquashSenseiData/` with `raw_videos`, `extracted_frames`, `annotations`, one dataset folder each for ball, player, pose, racket and events, `processed_features`, `model_checkpoints` and `evaluation_results`. Keep large videos and datasets out of Git.

## Repository structure

Create modules only when they are needed.

```text
squash-sensei/
  README.md  requirements.txt  pyproject.toml  .gitignore
  configs/        video, court, player, pose, ball, racket, tracking (.yaml)
  data/           samples/  annotations/
  src/
    ingestion/      video_loader, frame_extractor
    calibration/    court_detector, homography
    detection/      player_detector, ball_detector, racket_detector
    tracking/       player_tracker, ball_tracker, trajectory_predictor, confidence_manager
    pose/           pose_estimator, pose_interpolator, graph_builder
    events/         hit_detector, bounce_detector, rally_detector
    features/       movement, ball, swing, feature_pipeline
    performance/
    fatigue/
    correction/     technique_classifier, reference_library, imitation_policy, rl_policy
    coaching/       llm_interface
    evaluation/     detection, tracking, trajectory metrics
    visualization/  tracking, pose, trajectory overlays
  notebooks/      01 video, 02 players, 03 pose, 04 ball labels, 05 ball training, 06 ball tracking, 07 evaluation
  tests/          video, calibration, tracking, missing data, features
  models/         model_registry.yaml
```

## Roadmap

| Phase | Work | Deliverable |
| --- | --- | --- |
| 0 | Repo, Python environment, Claude Code, Colab, first footage | Working setup |
| 1 | Loading, frames, FPS checks, contact sheets, manual court calibration | Reliable preprocessing |
| 2 | Player tracking and pose, confidence, annotated video | Player and pose prototype |
| 3 | Ball labels, TrackNet and detector tests, resolution comparison | Ball detector |
| 4 | Kalman filter, gap handling, occlusion tests | Ball track with uncertainty |
| 5 | Racket, hits, bounces, rallies, first shot types | Structured events |
| 6 | Common schemas, Parquet and JSON export, debug tools | Validated perception dataset |
| 7 | Speed, recovery, coverage, shots, weak zones | First performance report |
| 8 | Baselines, early against late match | Fade report |
| 9 | Professional examples, coach labels, reference library, overlays | Form correction prototype |
| 10 | Player demonstrations, coaching labels, cloned policy | Adaptive recommendations |
| 11 | State, action, reward, offline validation, controlled trials | Personalised coaching policy |

## Evaluation

A phase is finished when its output has been measured, not when the code runs.

| Component | Measures |
| --- | --- |
| Player tracking | Precision, recall, ID switches, fragmentation, position error |
| Pose | Keypoint error, visibility accuracy, temporal stability, share of usable frames |
| Ball detection | Precision, recall, confidence, position error |
| Ball tracking | Continuity, prediction error by gap length, recovery rate, uncertainty calibration |
| Racket | Precision, recall, head position and orientation error, continuity |
| Events | Hit precision and recall, timing error, rally boundaries, shot accuracy |

## Engineering rules

1. Build and validate one component at a time on real squash footage.
2. Use pretrained models first and fine-tune only where needed.
3. Never split training and validation within one video.
4. Keep timestamps, confidence, source, coordinate system and model version on every record.
5. Never turn a missing or predicted value into an observation.
6. Keep model interfaces independent and use plain calculations where possible.
7. Save checkpoints and configs so experiments can be repeated.
8. No RL before the supervised coaching works.

## First demonstration

Do not start with fatigue, scoring, cloning, RL, the coaching interface or a backend. The first demo is one squash video showing:

- Player boxes with stable IDs and skeletons.
- Ball detections, predictions in short gaps and the trajectory.
- Detected and predicted points drawn differently, with confidence.

## Working with Claude Code

Loop for each component: discuss it, understand its inputs and outputs, build it, test on real footage, measure, document, move on. Keep `PROJECT_STATUS.md`, `MODEL_REGISTRY.md` and `DECISIONS.md` up to date.

Instructions for Claude Code:

- Act as senior computer vision engineer and ML architect, and build in small steps.
- First read this document, inspect the repo, find gaps and risks, and propose the smallest first step.
- Explain each model before using it: what it does, input, features, output, why it is needed, training, evaluation and link to the next stage.
- Compare alternatives where the trade-off is real.
- Write modular, typed, tested Python with error handling and documented schemas, compatible with Colab.
- Do not rewrite or replace working code without saying why, or invent results.
- Start with Phase 0 and 1. Do not train the ball detector yet.

## References

- [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [Ultralytics training](https://docs.ultralytics.com/modes/train) and [tracking](https://docs.ultralytics.com/modes/track)
- [MediaPipe Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
- [MMPose](https://mmpose.readthedocs.io/en/latest/overview.html) and [rtmlib](https://github.com/Tau-J/rtmlib)
- [OpenCV](https://docs.opencv.org/4.x/)
- [ByteTrack](https://github.com/FoundationVision/ByteTrack)
- [Multi-player tracker for squash](https://doi.org/10.3390/app10248793)

## Related work and overlap

The form correction idea already exists in other sports, so RL plus imitation alone is not a new claim.

| Work | What it does | Gap left for Squash Sensei |
| --- | --- | --- |
| [RL golf swing correction](https://pmc.ncbi.nlm.nih.gov/articles/PMC12845935/) | A PPO agent nudges 2D joints toward one professional’s swing | One shared policy, no learning from the player’s response, five amateurs |
| [ExpertEdit](https://arxiv.org/html/2604.10466v1) | Edits a novice’s own motion using a model trained on experts, no RL | Basketball, soccer and karate, needs 3D pose |
| [ExpertAF](https://arxiv.org/pdf/2408.00672) | Generates coaching feedback from video | Not squash |
| [SquashSight](https://www.mdpi.com/2504-2289/10/11/369) | Single-camera squash tracking, stroke and shot analysis | No form correction described in the part read |
| [PersonalSquashTrainer](https://github.com/soniasalmann/PersonalSquashTrainer) | YOLO pose, ball tracking and an LLM coach for squash | No imitation learning or RL mentioned |

A defensible claim for the paper: form coaching for amateur squash players that adapts over sessions to how each player responds, from a single low phone camera. This search did not turn up that combination, but it was not a full literature review.
