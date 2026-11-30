# Architecture

```mermaid
classDiagram
 class NuScenesDataset
 class LidarFrame
 class NuScenesCameraDataset
 class CameraFrame
 class LidarObjectDetector
 class DetectionResult
 class BoundingBox3D
 class Tracker
 class Track
 class BoundingBoxProjector
 class FrameQueue
 NuScenesDataset --> LidarFrame
 NuScenesCameraDataset --> CameraFrame
 LidarObjectDetector --> DetectionResult
 DetectionResult --> BoundingBox3D
 Tracker --> Track
 BoundingBoxProjector ..> BoundingBox3D
```

The LiDAR loader supplies points, calibration, ego pose and annotations. The detector operates in ego coordinates; detection centers are transformed into world coordinates before tracking. Projection operates on the original detected boxes, not Kalman-smoothed 3D geometry. Camera loaders supply images and calibration. The fusion worker uses a deep copy of the detection-to-track mapping and a snapshot of live IDs, so it does not mutate the active tracker. Evaluation and association records are emitted after scene processing. This is a replay/evaluation architecture rather than a live sensor service.
