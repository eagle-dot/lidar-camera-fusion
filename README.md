# LiDAR–Camera Fusion on nuScenes

A Python research framework for traditional LiDAR perception, camera projection, world-coordinate tracking and asynchronous object-level fusion. Validated on nuScenes v1.0-mini on NVIDIA Jetson Orin Nano. Camera observations are **annotation-derived oracles**, not independent image detections. This is a research baseline, not a production safety system.

## Architecture

```mermaid
flowchart TD
 D[nuScenes mini] --> P[Timestamp-paced producer]
 P --> Q[Bounded input queue]
 Q --> L[LiDAR loading and ego transform]
 L --> B[ROI, voxel, RANSAC, DBSCAN, PCA boxes]
 B --> T[World XY Kalman tracker]
 T --> K[Keyframe snapshot queue]
 D --> C[Camera loaders and calibration]
 K --> F[Single fusion worker]
 C --> F
 F --> A[Projection and oracle IoU association]
 A --> O[JSON and CSV evaluation]
 T --> S[LiDAR timing records]
```

## Results

| Metric | Offline | Timestamp-paced |
|---|---:|---:|
| Processed sweeps | 3935 | 3882 |
| Throughput (FPS) | 30.89 | 19.64 |
| Evaluated keyframes | 404 | 404 |
| Dropped sweeps | 0 | 53 |
| Oracle-confirmed precision | 95.14% | 95.14% |
| Recall | 32.42% | 32.42% |
| F1 | 48.37% | 48.37% |
| LiDAR P95 latency (ms) | 214.93 | 114.52 |

Offline throughput improves 15.13% over the v0.7 three-camera sequential baseline. Real-time replay does not guarantee deadlines: 1286 processed frames exceeded 50 ms. See [benchmarks](docs/benchmark_results.md) and [limitations](docs/limitations.md).

## Quick start

Use Python 3.10 or a compatible newer version. Install dependencies as described in [installation](docs/installation.md), and download the dataset separately using [dataset setup](docs/nuscenes_setup.md). Run from the repository root:

```bash
export NUSCENES_ROOT="$HOME/dev/open3d_tutorial/data/nuscenes"
python -m examples.evaluate_async --dataset "$NUSCENES_ROOT" --scene 0 --limit 20 --output output/smoke
python -m examples.evaluate_async --dataset "$NUSCENES_ROOT" --cameras 3 --capacity 2 --policy block --pace 0 --output output/offline
python -m examples.evaluate_async --dataset "$NUSCENES_ROOT" --cameras 3 --capacity 2 --policy drop-oldest --pace 1 --output output/realtime
```

For video use the sequential evaluator, not the asynchronous benchmark:

```bash
python -m examples.evaluate_multicamera --dataset "$NUSCENES_ROOT" --scene 0 --cameras 3 --video --output output/demo
```

## Documentation

- [Architecture](docs/architecture.md) and [asynchronous pipeline](docs/asynchronous_pipeline.md)
- [Coordinate systems](docs/coordinate_systems.md), [projection](docs/projection.md), [ego-motion evaluation](docs/ego_motion_evaluation.md)
- [Detection mathematics](docs/object_detection.md), [detection evaluation](docs/detection_evaluation.md), [tracking](docs/object_tracking.md)
- [Association](docs/object_association.md), [multi-camera fusion](docs/multi_camera_fusion.md)
- [Benchmarks](docs/benchmark_results.md), [limitations](docs/limitations.md), [roadmap](docs/roadmap.md), [changelog](CHANGELOG.md)

## Repository layout

`datasets/` reads nuScenes metadata and sensor files; `fusion/` handles transforms, projection and association; `perception/` implements geometric detection; `tracking/` implements the Kalman tracker; `evaluation/` defines metrics; `visualization/` renders overlays; `examples/` contains runnable experiments; `tests/` contains synthetic checks.

## Data and licensing

nuScenes is distributed separately by its provider: https://www.nuscenes.org/. Obtain the data under its applicable terms. Dataset files and generated dataset imagery are not included in this documentation package. Source-code licensing must be approved by the rights holder before public release.
