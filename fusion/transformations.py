import numpy as np


def transform_points(points, T):
    """
    Transform Nx3 points using a 4x4 rigid transformation.

    T maps the source coordinate system into the target
    coordinate system.
    """
    points = np.asarray(points)
    T = np.asarray(T)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected Nx3 points")

    if T.shape != (4, 4):
        raise ValueError("Expected 4x4 transformation")

    R = T[:3, :3]
    t = T[:3, 3]

    return points @ R.T + t


def lidar_to_camera_transform(
    T_ego_lidar,
    T_world_ego_lidar,
    T_ego_camera,
    T_world_ego_camera,
    compensate_motion=True
):
    """
    Compute LiDAR-to-camera transformation.

    When compensate_motion is False, assume that the
    LiDAR and camera have the same ego pose.
    """

    if not compensate_motion:
        return (
            np.linalg.inv(T_ego_camera)
            @ T_ego_lidar
        )

    T_world_lidar = (
        T_world_ego_lidar @ T_ego_lidar
    )

    T_world_camera = (
        T_world_ego_camera @ T_ego_camera
    )

    T_camera_lidar = (
        np.linalg.inv(T_world_camera)
        @ T_world_lidar
    )

    return T_camera_lidar
