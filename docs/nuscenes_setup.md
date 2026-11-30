# nuScenes setup

Register at https://www.nuscenes.org/ and obtain the v1.0-mini archive under the applicable data terms. Extract it into a directory outside the repository or an ignored `data/` directory. Expected layout:

```text
nuscenes/
  v1.0-mini/scene.json
  v1.0-mini/sample.json
  v1.0-mini/sample_data.json
  v1.0-mini/calibrated_sensor.json
  v1.0-mini/ego_pose.json
  v1.0-mini/sensor.json
  v1.0-mini/sample_annotation.json
  v1.0-mini/instance.json
  v1.0-mini/category.json
  samples/
  sweeps/
  maps/
```

The loaders read metadata directly; no nuScenes SDK is required. `NuScenesDataset` selects scene sample tokens, sorts LIDAR_TOP records by timestamp, reads little-endian float32 records of five values, and attaches annotations only to keyframes. `NuScenesCameraDataset` reads images, intrinsics and sensor/ego poses. Timestamps are converted from microseconds to seconds. The asynchronous evaluator defaults to scene indices 0–9; it is specifically designed for mini. Do not redistribute the data with the repository.
