# Limitations

- Camera observations are annotation-derived, with no independent camera detector or occlusion reasoning. Shared annotations can inflate apparent fusion benefit.
- Only keyframes are evaluated for fusion. Camera-only observations do not become new 3D objects. F2 duplicates F0.
- Forward rectangular ROI and geometric clustering miss sparse, distant, occluded or merged vehicles. PCA boxes are upright approximations.
- Ego-motion compensation does not deskew LiDAR or interpolate moving annotations to camera time.
- Association is per view, with best IoU per detection, not global multi-view identity optimization.
- The paced experiment preserved keyframes but queue policy does not prioritize them. Tracking identity and speed under frame loss are not validated.
- Average throughput is near sensor rate, but P95 and deadline compliance fail the 50 ms target. No deterministic or safety-critical real-time claim is justified.
- The evaluator is tied to nuScenes mini; no KITTI, Waymo or live hardware adapter is supplied.
- Source documentation was prepared from the v0.8.1 archive. Historical benchmark values were supplied from prior runs; no fresh Jetson replay was performed during documentation preparation.
