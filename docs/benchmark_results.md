# Benchmark results

Historical user-run experiments on Jetson Orin Nano, nuScenes mini, three cameras, IoU gate 0.30, capacity 2 for v0.8.1. No video. Values are rounded from reported results; raw dataset and logs are not included. Commands in README reproduce the configurations, not necessarily identical timings.

| Metric | v0.7 | v0.8.1 offline | v0.8.1 paced |
|---|---:|---:|---:|
| Sweeps processed |3935|3935|3882|
| Keyframes |404|404|404|
| Dropped LiDAR |0|0|53|
| Dropped fusion |—|0|0|
| FPS |26.83|30.89|19.64|
| Elapsed seconds |146.67|127.39|197.66|
| F1 TP / FP / FN |666 / 34 / 1388|666 / 34 / 1388|666 / 34 / 1388|
| F1 precision / recall / F1 |95.14 / 32.42 / 48.37%|95.14 / 32.42 / 48.37%|95.14 / 32.42 / 48.37%|

F0 uses visible LiDAR detections, F1 uses matched detections, F2 currently equals F0. Ground truth consists of projected target vehicle annotations with centers inside ROI and positive LiDAR point count. Matching uses world XY distance <=2 m with one-to-one assignment. Unmatched predictions near excluded annotations are ignored only when not near eligible annotations. Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN). These are not official nuScenes AP/NDS metrics. The front-only F1 subset uses detections visible in front and matched in any selected camera.

Offline F0: TP 695, FP 1524, FN 1359; paced F0: 695,1518,1359. Offline F0 precision 31.32%; oracle-confirmed FP reduction 97.77% with 29 fewer true positives. Oracle observations and evaluation labels derive from the same annotations, so this is an ablation, not independent detector validation.

| Paced timing (ms) | Mean | P95 | Max |
|---|---:|---:|---:|
| Queue |10.90|60.06|98.39|
| Detection |34.66|68.53|143.43|
| Tracking |2.12|3.07|228.88|
| LiDAR latency |48.96|114.52|351.29|
| Fusion service |144.13|297.80|484.29|
| Fusion latency |181.26|347.71|559.80|

53/3935 (1.35%) sweeps dropped; 1286/3882 processed sweeps exceeded 50 ms. Including dropped sweeps, 1339/3935 (34.03%) failed the deadline. All 404 keyframes survived in this run, not by guarantee. Aggregate F1 equality does not establish identical per-frame results. Scene 6 dropped 23 of 399 sweeps, the largest loss among the ten scenes.

Outputs: `summary.json` contains overall and scene metrics, timing statistics and deadline count. `associations.csv` contains scene/frame/track, status, track confirmation, cached category/age, IoU, speed, front camera offset and selected camera. `lidar_timings.csv` contains scene/frame/keyframe and stage timing. `fusion_timings.csv` contains scene/frame/service and latency. CSV files are written only when corresponding records exist.
