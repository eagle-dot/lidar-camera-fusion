# LiDAR–Camera Fusion on nuScenes

A Python research framework for traditional LiDAR perception, camera projection, world-coordinate tracking and asynchronous object-level fusion. Validated on nuScenes v1.0-mini on NVIDIA Jetson Orin Nano. Camera observations are **annotation-derived oracles**, not independent image detections. This is a research baseline, not a production safety system.


## Video Demonstrations

The following demonstrations showcase the implemented perception, tracking, and multi-sensor fusion capabilities using nuScenes data on NVIDIA Jetson Orin Nano.

| Demonstration | Engineering capabilities | Video |
|---|---|---|
| Multi-camera fusion | Six-camera integration, 3D projection, object association | [Download MP4](https://github.com/eagle-dot/lidar-camera-fusion/releases/download/v1.0.0/01_multi_camera_fusion.mp4) |
| LiDAR 3D detection | Ground segmentation, DBSCAN, PCA bounding boxes | [Download MP4](https://github.com/eagle-dot/lidar-camera-fusion/releases/download/v1.0.0/02_lidar_3d_detection.mp4) |
| Object-level fusion | Camera-LiDAR association, IoU, Hungarian algorithm | [Download MP4](https://github.com/eagle-dot/lidar-camera-fusion/releases/download/v1.0.0/03_object_level_fusion.mp4) |
| Vehicle tracking | Kalman filtering, persistent object IDs, velocity estimation | [Download MP4](https://github.com/eagle-dot/lidar-camera-fusion/releases/download/v1.0.0/04_vehicle_tracking.mp4) |

All demonstration videos are available in the [v1.0.0 release](https://github.com/eagle-dot/lidar-camera-fusion/releases/tag/v1.0.0).

## Visual Showcase

![LiDAR-Camera Fusion Showcase](media/video_comparison.jpg)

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


## Data and Licensing

### Project Purpose

This project is an independent research and educational initiative intended to share engineering knowledge, demonstrate LiDAR-camera fusion techniques, and contribute to the open-source community.

### Source Code

The original source code is released under the MIT License and is freely available for use, modification, and distribution.

See [LICENSE](LICENSE) for details.

### Dataset and Demonstration Media

This project uses the nuScenes dataset, which is distributed separately by its provider:

https://www.nuscenes.org/

Users must obtain the dataset directly from its provider and comply with its applicable terms of use.

Demonstration images, videos, and visualizations derived from nuScenes remain subject to the applicable dataset terms and the [CC BY-NC-SA 4.0 License](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The MIT License does not extend to nuScenes data or dataset-derived media. The original dataset is not distributed with this repository.

### Acknowledgments

Special thanks to the nuScenes team and Motional for making this valuable dataset available to the research community.

**Reference:**

Caesar et al., "nuScenes: A Multimodal Dataset for Autonomous Driving," IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020.
