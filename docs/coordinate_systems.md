# Coordinate systems

Use $T_{A\leftarrow B}$ to denote a rigid transform from frame B to frame A. For column vectors, $p_A=R p_B+t$. In NumPy, points are rows, so `transform_points` computes `points @ R.T + t`.

nuScenes quaternions are stored as (w,x,y,z) and reordered to (x,y,z,w) for SciPy. Ego coordinates use forward x, left y and up z; camera projection uses right x, down y and forward z. World coordinates are the dataset global frame.

For LiDAR at time $t_l$ and camera at $t_c$:

$$T_{C\leftarrow L}=(T_{W\leftarrow E_c}T_{E\leftarrow C})^{-1}T_{W\leftarrow E_l}T_{E\leftarrow L}$$

Without ego-motion compensation, use $T_{E\leftarrow C}^{-1}T_{E\leftarrow L}$. The asynchronous evaluator already transforms boxes to ego at LiDAR time, so it uses $T_{W\leftarrow C}^{-1}T_{W\leftarrow E_l}$ for those boxes. This compensates ego pose differences, not moving-object motion or per-point scan distortion.
