# Asynchronous replay

```mermaid
sequenceDiagram
 participant P as Producer
 participant Q as Input queue
 participant L as LiDAR and tracker
 participant F as Fusion queue
 participant W as Fusion worker
 participant C as Camera executors
 P->>Q: Index, due time, submission time
 Q->>L: Chronological retained frame
 L->>L: Load, detect, track
 opt LiDAR keyframe
 L->>F: Snapshot
 F->>W: Fusion job
 W->>C: Parallel image loads
 C-->>W: Images and projectors
 W->>W: Oracle association and evaluation
 end
```

`FrameQueue` uses a deque and condition variable. Both queues have the configured capacity (default 2). `block` waits for space; `drop-oldest` removes the oldest queued item, including potentially a keyframe. The producer schedules from dataset timestamps: due = start + (timestamp - origin)/pace. Pace 0 is unpaced, 1 is original speed, 2 is double speed. Drop-oldest requires positive pace. Tracking is sequential on retained sweeps. One fusion worker owns association state; one single-worker executor per camera loads images concurrently. Queues are closed and workers joined at shutdown.

CLI: `--dataset` and `--output` required; `--scene` optional (all ten by default); `--limit` positive sweep count per scene; `--iou` default .3; `--cameras` 1/3/6; `--pace` default 0; `--capacity` default 2; `--policy` block/drop-oldest. No video option in this evaluator.

Timing: queue_ms is dequeue minus submission; detection_ms includes loading, transforms and detection; tracking_ms measures tracker update; LiDAR latency_ms is tracker completion minus due time. Fusion service_ms measures the fusion worker operation, and fusion latency_ms measures completion minus the original LiDAR due time. Queue wait is not the entire scheduling delay. FPS is processed sweeps divided by summed scene execution time, excluding dataset initialization. Offline latency includes backpressure and is not a real-time deadline metric.
