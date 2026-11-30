# Multi-camera fusion

The channel order is FRONT, FRONT_LEFT, FRONT_RIGHT, BACK, BACK_LEFT, BACK_RIGHT (each prefixed CAM_). Supported counts are 1, 3, 6. Three is the asynchronous default. Cameras must share the LiDAR keyframe sample token and be within 50 ms. The front view is required for evaluation. Each view independently associates projected LiDAR boxes with annotation-derived rectangles. Visible detections are unioned by detection index; oracle counts are unioned by instance token. The highest IoU wins per detection. This does not enforce globally unique annotation-to-detection matches across cameras.

| v0.7 cameras | FPS | F1 | Precision |
|---|---:|---:|---:|
| 1 | 32.97 | 34.92% | 93.75% |
| 3 | 26.83 | 48.37% | 95.14% |
| 6 | 21.00 | 48.58% | 94.67% |

Coverage and eligible ground truth differ across camera counts; F1 is not a controlled same-population comparison. The forward ROI limits rear-camera benefits. Three cameras were selected for the throughput/coverage tradeoff.
