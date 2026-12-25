# Running Method D on Kaggle (first-time user, zero clicks during the run)

Research use only. Keep the dataset PRIVATE (the videos are recordings that must not be redistributed). Never put `data/annotations/` (identity labels) in it.

## 0. Before you start
- Free Kaggle account, phone-verified (Kaggle requires this to turn Internet on and to use the GPU). GPU quota is about 30 h per week; this run needs about 1 h.
- Wait until the caches for all three clips are finished (today only 141504 is complete; 141318 has detections but no poses yet; 140400 has no cache yet). You can rebuild the dataset later as a new version.
- Open `methods/D_sam2/config.yaml` and set `a_rule` for 141318 and 140400 to `left` or `right` (who is A at that clip's first clean frame). Until you do, the script refuses those two clips (the notebook then reports them as FAILED and still runs the others). 141504 is already `left` (first clean frame = frame 0, the left player is the black shirt).
- Court corners for 141318/140400 must be confirmed; otherwise the notebook refuses them unless you set `ALLOW_UNCONFIRMED = True` (development only; recorded in run_meta.json).

## 1. Build the upload folder
Make a new empty folder, e.g. `C:\kaggle_upload\squash_d`, and copy these with the SAME relative paths (the notebook finds the folder by looking for `methods/D_sam2/run_method_d.py`):

| What | Path inside the folder | Size |
| --- | --- | --- |
| People code | `src/squash_sensei/` (whole folder, skip `__pycache__`) | about 0.45 MB |
| Thresholds and clip list | `configs/people.yaml` | 2 KB |
| Method D code | `methods/D_sam2/method_d.py`, `run_method_d.py`, `config.yaml` | about 20 KB |
| Videos | `v1_clips/Recording 2026-12-24 141504.mp4`, `... 141318.mp4`, `... 140400.mp4` | 32.1 + 34.0 + 32.0 MB |
| Per clip (x3) cache | `outputs/<clip_id>/cache/detections.csv`, `poses.npz` (and `cache_meta.json`) | 141504: 0.7 MB; others about the same when finished |
| Per clip (x3) court | `outputs/<clip_id>/court/court_calibration.json` | 2 KB |
| Per clip (x3) frame times | `outputs/<clip_id>/timestamps.csv` | 32 to 40 KB |
| Per clip, optional | `outputs/<clip_id>/players/overlaps_iou.csv` | under 1 KB |
| Checkpoint, optional | `sam2.1_hiera_base_plus.pt` at the top of the folder | 323 MB |
| Offline pip wheels, optional | `wheels/` (only if you do not want Internet ON) | tens of MB |

Total about 100 MB without the checkpoint, about 430 MB with it. `<clip_id>` = `recording_2026-12-24_141504`, `recording_2026-12-24_141318`, `recording_2026-12-24_140400`. Do not copy the PNG overlays, `players/*.jpg`, or anything under `data/`. The weights can be left out: the notebook downloads them from Meta if Internet is on.

Zip the folder contents (so `src`, `configs`, `methods`, `outputs`, `v1_clips` are at the top level of the zip). Kaggle unzips automatically on upload.

## 2. Create the dataset
1. kaggle.com > left menu **Datasets** > **+ New Dataset**.
2. Drag the zip (or the folder) into the box. Wait for the upload to finish.
3. Title: `squash-d-inputs`. Visibility: **Private**. Click **Create**.
4. Open the dataset page > **Data** tab and check you can browse `methods/D_sam2/run_method_d.py` and `outputs/...`. If the folders are nested one level deeper that is fine; the notebook searches for them.

## 3. Create the notebook
1. kaggle.com > **Code** > **+ New Notebook**.
2. **File > Import Notebook** and choose `methods/D_sam2/kaggle_run_method_d.ipynb` from your project.
3. Right panel **Input > Add Input**: pick your private `squash-d-inputs` dataset (Your Datasets).
4. Right panel **Session options** (or Settings): **Accelerator = GPU T4 x2** (or P100), **Internet = On**. Persistence can stay "No persistence".
5. Optional edits in the first code cell: `MODEL` (default `base_plus`), `ALLOW_UNCONFIRMED`.

## 4. Run
1. Top right **Save Version**, choose **Save & Run All (Commit)**, then **Save**. Do not use "Quick Save".
2. Close the tab if you like. Nothing needs a click; the run happens on Kaggle's servers.
3. Expected time (an estimate, not measured on a GPU): model load and frame loading 2 to 4 min per clip, propagation about 5 to 15 min per clip on a T4, so roughly 30 to 60 min for all three. The commit limit is 12 h.
4. Watch under **Code > Your Work > the notebook > Versions** (or the bottom-left "Active events"). A green tick means finished.

## 5. Download the results
1. Open the finished version > **Output** tab. You will see `outputs/<clip_id>/` folders with `people_tracks.csv`, `mask_diagnostics.csv`, `run_meta.json`, `run_log.txt`, `overlay.mp4`.
2. Click the download icon (**Download All** downloads a zip).
3. Unzip and copy each clip folder into the project as `methods/D_sam2/output/<clip_id>/` (the same file names). The `people_tracks.csv` there is what the scoring script reads.
4. Open the notebook's last cell output: it lists per-clip OK/FAILED, state counts, GPU peak memory, RAM and run times (also in each `run_meta.json`: `cuda_peak_alloc_mb`, `peak_ram_gb`, `total_runtime_s`).

## 6. If something fails
- "no GPU" or "Internet off": fix the settings in step 3.4 and run again.
- A clip FAILED with `a_rule ... not set`: edit `config.yaml` in the dataset (upload a new dataset version) and rerun.
- `pip` failure: check the log in the cell output. The notebook pins `sam2==1.1.0`, `hydra-core==1.3.2`, `iopath==0.1.10`; it needs Python 3.10+ and torch 2.5.1+, which current Kaggle images have.
- Out of memory (RAM): a smaller `MODEL` does not help (the frames dominate); run one clip per notebook (`CLIPS = [...]` in the first cell). Do not split a clip into pieces: that resets SAM 2's memory and is a different method.

## Memory expectations (calculated, not measured on Kaggle)
- Frames: full size is loaded into 1024x1024x3 float32 per frame on the CPU: 12.6 MB x 885 = about 11.1 GB (141504); 793 frames = 10.0 GB; 848 frames = 10.7 GB. Kaggle's GPU sessions have about 29 GB RAM, so this fits with room for SAM 2's per-frame memory (a few GB, kept on the CPU) and the overlay masks (stored bit-packed, under 0.5 GB). Expect peak RAM of about 15 to 20 GB per clip.
- VRAM: model plus working tensors only (frames and memory are offloaded), expected about 3 to 6 GB for base_plus, well below the 16 GB of a T4/P100. Measured value is written to `run_meta.json`.

## What could not be tested locally
- Anything on a GPU (no CUDA here): CUDA speed, GPU memory, fp32 behaviour on a T4/P100.
- The Kaggle notebook itself, the pip install on Kaggle's image, dataset path discovery under `/kaggle/input/`, the checkpoint download, Linux `resource` RAM reading.
- A full clip: only 3 to 4 frames of 141504 were run, on CPU with the tiny model (7.7 to 10 s per frame), and only overlay and CSV writing for those frames.
- The rows for the 141318/140400 clips (caches not finished; a_rule unset).
- Verified locally: the pure logic tests (assignment, coincidence, config refusal), the `a_rule` refusal, notebook cell syntax.
