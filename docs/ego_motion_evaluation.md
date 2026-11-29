# Ego-Motion Compensation Evaluation

## Version

v0.3.0

## Objective

Evaluate the geometric significance of ego-motion compensation for asynchronous LiDAR-camera projection using real-world autonomous driving data.

## Dataset and Platform

- Dataset: nuScenes v1.0-mini
- Sensors: LIDAR_TOP and CAM_FRONT
- Hardware: NVIDIA Jetson Orin Nano
- Camera resolution: 1600 × 900
- Maximum LiDAR range: 60 meters
- Synchronization: nearest timestamp
- Maximum permitted timestamp difference: 50 ms

## Evaluation Coverage

- Scenes: 10
- Accepted camera–LiDAR frame pairs: 2,342
- Common projected point observations: 6,450,611

## Global Results

| Metric | Mean | P95 | Maximum |
|---|---:|---:|---:|
| Absolute timestamp offset (ms) | 14.40342 | 15.74895 | 38.99700 |
| Ego translation (m) | 0.08074 | 0.19784 | 0.43940 |
| Ego rotation (degrees) | 0.05264 | 0.27332 | 0.88618 |
| Pixel displacement (px) | 4.31140 | 15.35228 | 81.91613 |

## Per-Scene Results

| Scene | Frames | Mean displacement (px) | P95 (px) |
|---|---:|---:|---:|
| scene-0061 | 224 | 4.437 | 12.058 |
| scene-0103 | 229 | 4.146 | 12.519 |
| scene-0553 | 237 | 0.029 | 0.063 |
| scene-0655 | 237 | 4.996 | 13.110 |
| scene-0757 | 237 | 0.923 | 4.510 |
| scene-0796 | 234 | 8.507 | 22.741 |
| scene-0916 | 240 | 6.278 | 14.197 |
| scene-1077 | 240 | 9.233 | 24.725 |
| scene-1094 | 232 | 5.203 | 16.448 |
| scene-1100 | 232 | 0.203 | 1.302 |

## Displacement Thresholds

| Threshold | Percentage |
|---|---:|
| Greater than 1 px | 63.909% |
| Greater than 2 px | 53.105% |
| Greater than 5 px | 31.500% |
| Greater than 10 px | 13.205% |
| Greater than 20 px | 2.169% |

## Visibility

- Static visible observations: 6,554,075
- Compensated visible observations: 6,453,795
- Common observations: 6,450,611
- Visibility IoU: 98.3736%

## Engineering Findings

1. Ego-motion compensation produces significant projection changes even when sensor timestamp differences are small.
2. Nearby points generally experience larger displacement than distant points.
3. Translation dominates displacement in some driving conditions, while rotation can dominate in others.
4. Near-stationary scenes produce negligible displacement, consistent with the expected identity relative transformation.
5. Both translation and rotation should be included in asynchronous LiDAR-camera projection on moving platforms.

## Limitations

- Pixel displacement measures the difference between two projection methods, not absolute projection error.
- No independent pixel-level ground truth was used.
- Independently moving objects are not motion-compensated.
- Intra-sweep LiDAR deskewing is not implemented.
- Dataset-wide translation and rotation decomposition remains optional future work.
- Skipped-frame totals are not included in the aggregated results.
- Results are limited to nuScenes mini and the front camera.

## Conclusion

The evaluation demonstrates the geometric significance of full rigid-body ego-motion compensation. Ego-motion compensation will remain enabled by default in subsequent LiDAR-camera fusion development.
