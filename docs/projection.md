# Projection

For camera point $(X,Y,Z)$ with positive depth, $u=f_xX/Z+c_x$, $v=f_yY/Z+c_y$ for the usual zero-skew intrinsic matrix. In general, multiply by K and divide by the third homogeneous component. `LidarCameraProjector` filters by depth, distance and image bounds. `BoundingBoxProjector` transforms eight box corners, clips the twelve edges at the near plane, projects surviving endpoints and intersects the projected convex hull with the image rectangle. The resulting axis-aligned image rectangle is used for IoU association. Clipping avoids division by zero and handles boxes partly behind the camera. Projection visibility is geometric, not an occlusion test.

Example: with focal lengths 800 px, principal point (800,450), and camera point (2,1,20) m, the projected pixel is (880,490). This is illustrative, not a measured calibration.
