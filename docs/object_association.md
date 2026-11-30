# Object-level association

`fusion.object_association.iou_matrix` accepts finite positive-area xyxy boxes. IoU is intersection area divided by union area. For boxes [0,0,2,2] and [1,0,3,2], intersection=2, union=6, IoU=1/3. The default gate is 0.30. Hungarian assignment minimizes 1-IoU for valid pairs; invalid pairs receive a penalty greater than the maximum possible valid assignment cost, prioritizing valid match cardinality. Invalid assignments are discarded.

Camera rectangles are projected ground-truth 3D annotations. They are not image detector predictions. The fusion evaluator retains the best IoU match per LiDAR detection across views. A track category is cached from the last matched observation, with age recorded in seconds. Camera-only observations are counted, not converted into 3D detections.
