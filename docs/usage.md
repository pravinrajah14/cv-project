# Datasets and usage

Getting the data, calibrating a camera, and reproducing the results from raw footage.

## Datasets

**Primary — NGSIM, US-101 (Hollywood Freeway), single camera, one segment.**
Free, no registration wall for the trajectory data or the video (verified
directly against the live Socrata endpoints — see `scripts/download_ngsim.py`
and `scripts/estimate_time_offset.py`). The trajectory CSV already contains,
per vehicle per 0.1 s frame: position, instantaneous speed, lane, and —
critically — `Space_Headway` and `Time_Headway`: real ground truth for exactly
what this project estimates.

- Site: southbound US-101, Los Angeles, 2005-06-15, three 15-minute periods
  (`0750am-0805am`, `0805am-0820am`, `0820am-0835am`), 8 synchronized cameras.
- v1 uses **one camera, one segment** (default: camera 4, `0750am-0805am`) —
  not all 8 cameras, not the full 45 minutes.
- **Known GT caveat**: NGSIM's own trajectory reconstruction has documented
  noise/smoothing artifacts (see the follow-up literature on re-processing
  NGSIM trajectories). Reported errors below include this noise floor — they
  are not purely "our pipeline's error."
- **Definition mismatch to expect**: NGSIM's `Space_Headway` is measured
  front-center-to-front-center; this pipeline's headway is measured
  contact-point-to-contact-point (bbox bottom-center). Expect a roughly
  constant offset on the order of one vehicle length — that's why
  `evaluate.py` reports signed **bias**, not just MAE/MAPE.

**Stretch/optional — BrnoCompSpeed.** Purpose-built for monocular speed
validation (LIDAR light-barrier ground truth, published camera calibration).
Access requires emailing the dataset author — not wired into this repo yet.

UA-DETRAC was considered and ruled out: no speed/position ground truth.

### Getting the data

```bash
python scripts/download_ngsim.py --camera 4 --time-window 0750am-0805am
```

Downloads `data/us101_trajectories_0750am-0805am.csv` (ground truth for that
one 15-minute window — the full US-101 table is ~4.8M rows across all three
periods, so this filters server-side rather than pulling everything) and
`data/sb-camera4-0750am-0805am.avi` (~380 MB). **Open the video and confirm
it's a straight, unobstructed mainline segment** — the US-101 study area
includes an on-ramp/off-ramp merge, which is out of scope for v1 (see
[scope](research_notes.md#out-of-scope-for-v1)) — before calibrating. Try a different `--camera` if the default view
includes the merge.

## Usage

Two calibration paths exist. Use the ground-truth-anchored one when validating
against NGSIM (it's what produced the numbers in [Results](research_notes.md#results));
use the manual one for footage with no ground truth available.

```bash
# 1. Download data
python scripts/download_ngsim.py --camera 4 --time-window 0750am-0805am

# 2a. Calibrate automatically against ground truth (recommended for NGSIM):
#     tracks our own detector/tracker for --num-frames, matches its pixel
#     positions against real vehicle positions at the same instants via
#     iterative nearest-neighbor fitting, and resolves the direction-of-travel
#     ambiguity (see Limitations) using tracked motion. Needs a
#     camera-coverage polygon for the chosen camera (US-101 only, all 8
#     cameras, in evaluation/ngsim_camera_coverage.py).
python scripts/estimate_time_offset.py --location us-101 --time-window 0750am-0805am
python scripts/calibrate_from_gt.py data/sb-camera4-0750am-0805am.avi \
    --camera 4 --gt-csv data/us101_trajectories_0750am-0805am.csv \
    --video-start-epoch-ms <value from estimate_time_offset.py> --num-frames 900 \
    --out results/homography.json

# 2b. ...or calibrate manually (interactive; for footage without ground truth).
#     To still validate against NGSIM this way, calibrate directly in NGSIM's
#     coordinate frame — see the docstring in scripts/calibrate.py.
python scripts/calibrate.py data/sb-camera4-0750am-0805am.avi --out results/homography.json

# 3. Define lane boundaries. With ground truth, derive them directly from
#    real per-lane lateral positions:
python scripts/derive_lanes_from_gt.py --camera 4 \
    --gt-csv data/us101_trajectories_0750am-0805am.csv --out results/lanes.json

#    ...or, without ground truth, click them on a reference frame:
python scripts/calibrate_lanes.py data/sb-camera4-0750am-0805am.avi \
    --homography results/homography.json --out results/lanes.json

# 4. Run the full pipeline — on a frame range held out from calibration
#    fitting, so the reported accuracy isn't inflated by evaluating on the
#    same data the homography was fit to. Omit --max-frames to run to the
#    end of the clip (what produced the Results numbers below); add it back
#    for a quicker spot-check.
python scripts/run_pipeline.py data/sb-camera4-0750am-0805am.avi \
    --homography results/homography.json --lanes results/lanes.json \
    --start-frame 900 \
    --out results/trajectories.csv

# 5. Evaluate against NGSIM ground truth
python scripts/evaluate.py results/trajectories.csv \
    --gt-csv data/us101_trajectories_0750am-0805am.csv \
    --video-start-epoch-ms <value from step 2a> \
    --out results/metrics.json
```
