# Research notes

Validation method, full results, and every experiment that did not work out.

## Status

**Working, verified end to end** — not just "the code runs," but checked
against real data at every stage:
- Full pipeline (detect → track → calibrate → assign lanes → headway/speed)
  runs on real NGSIM footage and produces non-garbage numbers
- Automated, ground-truth-anchored calibration — no manual point-clicking
  needed for NGSIM footage specifically
- Validated against real ground truth on **two independently calibrated
  cameras**, each on a held-out evaluation window the calibration never saw
  (see [Results](#results) for the actual numbers — they're modest, not great)
- 63 unit tests, all passing, covering every pure-logic module without
  needing the video/model downloads

**Explored and explicitly not adopted** — kept in the code as tested,
documented, off-by-default options, not deleted, because the *why it didn't
work* is as informative as a feature that did (full writeups in
[Limitations](#limitations)):
- An alternate pixel reference point (`leading_edge_point`) for calibration
- Larger calibration frame counts
- Fine-tuning the detector on auto-labeled data — this one surfaced a real
  methodological bias in the auto-labeling process itself, not just a null result

**Planned, not started:**
- BrnoCompSpeed as a second, independent speed-only validation dataset —
  requires emailing the dataset author for access; not pursued
- A third NGSIM camera, or the full 45-minute dataset across all three time
  windows — would strengthen the generalization claim further

**Deliberately out of scope for v1** (not "todo" — see
[below](#out-of-scope-for-v1) for the full list): night/adverse-weather
footage, multi-camera stitching, real-time performance, non-straight road
geometry, long-occlusion re-identification.

## Validation methodology

`scripts/evaluate.py` matches each predicted (frame, track) to the nearest
ground-truth vehicle at the same instant (within a configurable distance
threshold) and reports, for both speed and headway:

- **MAE** — mean absolute error
- **MAPE** — mean absolute percentage error
- **bias** — signed mean error (surfaces systematic offsets, like the
  contact-point-vs-front-center definition mismatch above, instead of hiding
  them inside a symmetric-error metric)

broken out overall, by lane, and by whether the depth-based occlusion flag
was set. Numbers land in `results/metrics.json` — not just plots.

## Results

Two independently calibrated cameras, same site/window (US-101,
`0750am-0805am`). Each homography was fit on frames 0–899 and evaluated on
the held-out remainder of the clip — frames 900–9550, ~14.25 minutes the fit
never saw. Full numbers in `results/metrics_full.json` (camera 4) and
`results/metrics_cam2_full.json` (camera 2).

| Camera | Metric | MAE | MAPE | Bias | n |
|---|---|---|---|---|---|
| 4 | Speed | 3.58 m/s (8.0 mph) | 36.6% | −1.31 m/s | 4785 |
| 4 | Headway | 12.52 m | 54.7% | −6.99 m | 1644 |
| 2 | Speed | 4.68 m/s (10.5 mph) | 33.2% | −3.91 m/s | 9316 |
| 2 | Headway | 20.04 m | 66.0% | −18.42 m | 6195 |

Both cameras land in the same ballpark (speed MAE 3.5–4.7 m/s, headway MAE
12.5–20 m, consistently negative bias — expected, see the headway-definition
mismatch above), which is a reasonable generalization signal. Camera 2's
headway error is meaningfully worse, and its per-lane breakdown
(`results/metrics_cam2_full.json`) has one lane with only 90 matched points
and a much larger MAE than the rest — a rough edge worth noting, not
explained away, in a scene that's visibly busier (an adjacent ramp/plaza
generates extra detections; see below).

Take these as real data points, not a general accuracy claim — see
[Limitations](#limitations) for why: NGSIM's own ground truth carries
reconstruction noise, and this covers one site, one time window, two cameras.
**Four real bugs were caught only by actually running this evaluation twice**,
against real ground truth and a second camera — not by code review:

1. A ground-truth axis mix-up (`gt_x_m`/`gt_y_m` swapped) that silently
   zeroed out every match (n=0 everywhere, no error).
2. A direction-of-travel sign ambiguity inherent to fitting a homography from
   position snapshots alone (speeds came out uniformly negative where ground
   truth was positive) — position-only fitting can't tell which way is
   "forward."
3. A video downloader with no retry logic that died mid-download at 338/380MB
   with no way to resume.
4. **Found only by adding camera 2**: a plain least-squares homography fit
   can have a near-singular matrix (det ≈ −3.6×10⁻⁴) — reasonable residual on
   its own training points, but catastrophically wrong (positions off by tens
   of thousands of meters) for any pixel outside them — when a handful of
   wrong nearest-neighbor correspondences survive distance thresholding.
   Camera 4's fit happened not to trigger this; camera 2's did. Fixed with a
   RANSAC refit plus an explicit sanity bound
   (`Homography.is_within_calibrated_region`) that drops predictions far
   outside the calibrated region regardless of cause.

All four are in the git history. The pattern across all of them: every one
was invisible from reading the code, and each surfaced only by running the
full pipeline against real data — first against ground truth at all, then
against a second camera. That's the argument for treating this run's own
numbers, and any calibration/validation code, with some ongoing skepticism
rather than as settled once a first result looks plausible.

**A fifth issue, not in the code at all**: after fixing bug 4, camera 4's
full-clip re-run was launched *concurrently* with camera 2's — on a 16GB
machine, one of the two full detection+depth+tracking pipelines got silently
OOM-killed. No error, exit code 0, just a missing "wrote N rows" line and a
resource-tracker warning, with the old output file left untouched. That old
(pre-fix) file was then evaluated and reported as "confirmed unchanged" —
plausible-looking, wrong, and only caught by noticing the exit-code-0 process
had no actual success message. Corrected numbers are the ones above (camera
4's did move slightly: MAE 3.92→3.58 m/s speed, 13.47→12.52 m headway).
Moral: run one heavy pipeline job at a time on this hardware, and check logs
for the actual completion message, not just the exit code.

## Out of scope for v1

- Night / adverse-weather footage (daytime, clear-weather clip only)
- Multi-camera stitching or hand-off (single camera field of view only)
- Real-time/streaming performance (offline batch processing)
- Non-straight road geometry — merges, curves, ramps, intersections (straight
  through-traffic segment only; the default US-101 view must be checked for this)
- Long/heavy-occlusion re-identification beyond ByteTrack's IoU association
- Using depth for absolute distance (auxiliary occlusion signal only, per above)

## Limitations

Read before trusting any number this pipeline produces:

- **"Off-the-shelf" needed real tuning to work on this camera angle.**
  Stock `yolo11n` (nano), COCO-pretrained, essentially detects *nothing* on
  NGSIM's overhead camera view — confirmed directly: at confidence 0.05 it
  found zero vehicle boxes on a real frame with ~15 visible vehicles, only
  spurious `person`/`boat` guesses. `yolo11s` (small) at a lower confidence
  threshold (0.1) does detect vehicles reasonably. This isn't a fine-tuned
  model — both are stock COCO weights — but it's a real reminder that "2D
  detector + monocular depth, off-the-shelf" doesn't mean *any* off-the-shelf
  checkpoint works unmodified on an unusual camera angle; the working
  configuration was found empirically against this dataset (see
  `detection/detector.py`) and may need re-tuning for different footage.
- **NGSIM ground truth itself is noisy.** Reported errors are a floor, not a
  clean measure of pipeline error alone.
- **Planar-homography assumption.** Any road grade or calibration-point error
  biases longitudinal position, worse further from the camera (foreshortening).
- **Contact-point proxy.** Bottom-center-of-bbox approximates a vehicle's
  ground-contact point, but varies with vehicle type, pose, and viewing angle;
  only partially corrected by the depth-based occlusion heuristic.
- **Headway definition mismatch with NGSIM** (see above) — expect a
  systematic bias, not pure noise, when comparing to `Space_Headway`.
- **Depth's occlusion-handling benefit is not independently validated** — it's
  a plausible heuristic, exercised in the pipeline, but not measured in
  isolation against a ground truth for "was this the right occluder."
- **Speed uses only the longitudinal velocity component** — a simplification
  that under-represents speed during a lane change.
- **Two-camera, single-site validation.** Results describe US-101 during one
  15-minute window on two of its eight cameras — a real generalization check,
  not a claim about accuracy across sites, weather, or congestion levels.
- **Auto-calibration's direction check covers longitudinal only.**
  `calibrate_from_gt.py` resolves the direction-of-travel mirror ambiguity
  (see Results) using tracked motion, but doesn't run the equivalent check on
  the lateral axis — a lateral mirror is left undetected if the ICP fit
  happens to converge to one. It didn't in either run (per-lane metrics came
  out sane on both cameras), but that's an empirical observation, not a
  guarantee for other camera views.
- **The region-bound safeguard is a heuristic, not a real field-of-view
  mask.** `Homography.is_within_calibrated_region` rejects predictions far
  outside the calibrated points' bounding box (expanded by a margin) —
  it caught camera 2's extrapolation blowup, but a bad prediction that
  happens to land inside the box (rather than thousands of meters away)
  would sail through undetected. Camera 2's frame also includes a visually
  adjacent ramp/plaza area whose vehicles aren't in the tracked ground truth
  at all — its extra false-positive-prone detections were a direct
  contributor to that camera's near-singular homography fit.
- **A calibration-accuracy experiment that didn't pan out, kept in the code
  anyway.** `Detection.leading_edge_point` (bbox leading edge at vertical
  center, picked via `estimate_pixel_direction_sign`) was added on the
  reasoning that it's a closer geometric match to NGSIM's front-center
  definition than `contact_point` (bottom-center) for this near-overhead
  camera. Tested on camera 4: fitting residual improved slightly
  (2.73→2.66 m) and headway MAE improved slightly (12.52→11.74 m), but speed
  MAE got meaningfully *worse* (3.58→4.54 m/s, +27%) — a single bbox edge is
  noisier frame-to-frame than the box center (detection width jitters at this
  confidence threshold independently of position), and speed is a finite
  difference, which amplifies that noise more than headway's absolute-position
  alignment benefits from the better definitional match. Net effect: a wash,
  not a win, so it's off by default (`pixel_direction_sign=None` uses
  `contact_point` as before) — but it's a real, tested, documented option
  (`run_pipeline.py --pixel-direction-sign`) for anyone who wants to try
  pairing it with more aggressive smoothing, which might recover the speed
  cost while keeping the headway gain.
- **More calibration frames: also a wash, for an interesting reason.**
  Tried `--num-frames 3000` (vs. the default 900) on camera 4, controlling
  for the frame-range confound by evaluating both against the identical
  held-out window (frame ≥ 3000) rather than each against its own leftover
  frames. Fitting residual improved clearly (2.73→2.51 m, with 1571 matched
  points instead of 608 — a much better-conditioned fit) and n roughly
  doubled downstream, but the accuracy metrics moved in mixed directions:
  speed MAE got slightly *worse* (3.42→3.77 m/s) while its MAPE and bias
  improved; headway MAE improved slightly (12.57→12.19 m) while its MAPE got
  slightly worse. No metric moved by more than ~10%, in either direction.
  Reading: fitting-residual quality is not the accuracy bottleneck here — the
  4-5x larger source of error (detection/tracking noise, NGSIM's own GT
  noise floor, the contact-point-vs-front-center mismatch) doesn't shrink
  just because the homography fits its own training points better.
  `--num-frames` remains user-configurable for anyone who wants to explore
  further, but 900 stays the default since a much slower calibration step
  (3.3x the tracking time) bought no clear win.
- **Fine-tuning the detector: a real, informative failure — a hidden
  selection bias, not a code bug.** Since neither calibration experiment
  helped, and detection/tracking noise was the remaining suspect,
  `scripts/generate_training_labels.py` was built to auto-label training
  data: run the tracker, keep a detection's real bounding box as a label only
  if projecting it lands within 4 m of a real ground-truth vehicle at that
  instant, leave everything else unlabeled (no ground truth exists for pixel
  boxes here, so this is the only way to get any). Fine-tuned `yolo11s` for
  12 epochs on ~2,400 auto-labeled camera-4 frames (1,984 confirmed boxes),
  then recalibrated and re-evaluated on the identical held-out window used
  throughout. Headline numbers looked like a huge win — speed MAE
  3.58→1.94 m/s, headway MAE 12.52→6.52 m, both roughly halved — but MAPE
  got *worse* for both (36.6%→48.5%, 54.7%→77.9%) and total tracked vehicles
  collapsed from 432 to 180. Checking why: mean ground-truth speed in the
  fine-tuned model's matched sample was 5.87 m/s vs. the baseline's
  10.93 m/s — roughly half. The fixed 4 m confirmation radius doesn't
  account for velocity: a fast vehicle drifts further between the exact
  detection instant and GT's 0.1 s-quantized timestamp than a slow one does,
  so it's systematically less likely to land inside a fixed radius. The
  auto-labeled training set was accidentally skewed toward slow, congested
  traffic, and the fine-tuned model learned exactly that skew — it got much
  more confident on the conditions it was biased toward and much less
  sensitive to fast-moving vehicles, which is why coverage collapsed and why
  the same absolute error reads as a *worse* percentage against the smaller
  GT magnitudes left in its narrower sample. Not adopted: this is a
  different, narrower operating point, not a like-for-like improvement, and
  reporting the halved MAE numbers alone (without the coverage collapse and
  MAPE regression) would have been actively misleading. A principled fix
  would use a velocity-scaled confirmation radius, or resample training
  frames for balanced speed coverage, before trying this again.
