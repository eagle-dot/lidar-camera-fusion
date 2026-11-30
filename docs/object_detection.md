# Traditional LiDAR detection

The asynchronous evaluator uses `DetectorConfig(enable_truck_profile=True, dbscan_vertical_weight=.5)`, corresponding to the fixed weighted E2 configuration. The ego ROI is x=[0,60], y=[-15,15], z=[-1.5,4] m. Voxel size is 0.15 m; RANSAC distance threshold 0.20 m with 100 iterations. A ground plane must satisfy the configured normal and height checks. DBSCAN uses epsilon 0.50 and min_points 5; clusters need at least 10 points before box fitting.

For a plane $ax+by+cz+d=0$, point-to-plane distance is $|ax+by+cz+d|/\sqrt{a^2+b^2+c^2}$. RANSAC selects a consensus plane; invalid ground fits are not valid detections. Weighted DBSCAN uses coordinates (x,y,0.5z), equivalent to distance $\sqrt{\Delta x^2+\Delta y^2+0.25\Delta z^2}$. The original unscaled points determine geometry.

For centered XY points in matrix X, PCA uses $C=X^TX/(n-1)$. The largest-eigenvalue eigenvector defines the major horizontal axis; projected extrema define length and width, and z extrema define height. The upright box is filtered by vehicle dimension profiles. The standard length/width/height ranges are 1.5–7, 0.7–3, 0.6–3 m; truck profile extends coverage. Sparse or merged clusters can produce missed or incorrect boxes. Adaptive clustering and partial/merge experiments exist but are not enabled in the asynchronous baseline.
