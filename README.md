# Roadside Vehicle Headway Estimation

[![tests](https://github.com/pravinrajah14/cv-project/actions/workflows/tests.yml/badge.svg)](https://github.com/pravinrajah14/cv-project/actions/workflows/tests.yml)

Estimates each vehicle's **speed** and **headway** (distance to the vehicle ahead in its lane) from a single fixed roadside camera, with no LiDAR or stereo. Accuracy is measured against real vehicle trajectories from the NGSIM US-101 highway dataset.

## Pipeline

```mermaid
flowchart LR
    V[Video] --> D[YOLO11 detection]
    D --> T[ByteTrack tracking]
    V --> Z[Depth Anything V2]
    Z --> O[Occlusion check]
    T --> O
    O --> H[Ground-plane homography]
    H --> L[Lane assignment]
    L --> S[Speed and headway]
```

Because the camera never moves, a one-time homography maps image pixels to positions on the road in meters. Depth is used only to tell which of two overlapping vehicles is in front. When a vehicle is occluded, its position is extrapolated from its own track.

## Results

Two cameras were calibrated independently on the first 900 frames of each clip, then evaluated on the remaining 14 minutes, which calibration never saw.

| Camera | Metric | MAE | MAPE | Bias | Samples |
|---|---|---:|---:|---:|---:|
| 4 | Speed | 3.58 m/s | 36.6% | −1.31 m/s | 4,785 |
| 4 | Headway | 12.52 m | 54.7% | −6.99 m | 1,644 |
| 2 | Speed | 4.68 m/s | 33.2% | −3.91 m/s | 9,316 |
| 2 | Headway | 20.04 m | 66.0% | −18.42 m | 6,195 |

These errors are too large for operational use. The value of the project is in the end-to-end validation and in tracing where the error comes from:

- **Testing on a second camera exposed a serious bug.** A few bad point matches could make the homography nearly singular and throw positions off by thousands of meters. A RANSAC fit and a bounds check fixed it.
- **Fine-tuning the detector looked like a win but was not.** It roughly halved the absolute error, but the automatic labels favored slow vehicles, so the model lost more than half of its tracked vehicles. It was not adopted.
- **A better calibration fit did not improve accuracy.** That points to detection noise, ground-truth noise, and differing headway definitions as the main sources of error.

The [research notes](docs/research_notes.md) cover each experiment and its limitations.

## Quickstart

Requires Python 3.10 or later. Developed on an Apple M3 with 16 GB of memory.

```bash
git clone https://github.com/pravinrajah14/cv-project.git
cd cv-project
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests need no video or model downloads. Trajectories and metrics from the runs above are saved in `results/`.

Reproducing the results from raw footage takes a download of about 380 MB per camera and 15–40 minutes of processing. See [datasets and usage](docs/usage.md).

## Project structure

| Path | Contents |
|---|---|
| `src/roadside_headway/` | Detection, tracking, depth, calibration, headway, and evaluation |
| `scripts/` | Command-line tools for each stage, from download to evaluation |
| `tests/` | Unit tests |
| `results/` | Calibration files, trajectories, and metrics |
| `docs/` | Usage guide and research notes |

## License

MIT, see [LICENSE](LICENSE). Ultralytics YOLO11, a dependency, is licensed separately under AGPL-3.0.
