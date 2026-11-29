from dataclasses import dataclass

import numpy as np

from fusion.transformations import transform_points


@dataclass
class ProjectionResult:

    pixels: np.ndarray
    depth: np.ndarray
    distance: np.ndarray
    intensity: np.ndarray
    indices: np.ndarray
    points_camera: np.ndarray

    def __len__(self):
        return len(self.pixels)


class LidarCameraProjector:

    def __init__(
        self,
        intrinsic,
        image_width,
        image_height,
        min_depth=0.1,
        max_distance=60.0
    ):

        self.K = np.asarray(
            intrinsic,
            dtype=np.float64
        )

        self.width = int(image_width)
        self.height = int(image_height)

        self.min_depth = float(min_depth)
        self.max_distance = float(max_distance)

        if self.K.shape != (3, 3):
            raise ValueError("Expected 3x3 intrinsic matrix")

        if self.width <= 0 or self.height <= 0:
            raise ValueError("Invalid image dimensions")

        if self.min_depth <= 0:
            raise ValueError("min_depth must be positive")

        if self.max_distance <= 0:
            raise ValueError("max_distance must be positive")

    def project(self, points, T_camera_lidar):

        points = np.asarray(points)

        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("Expected Nx3 or NxM points")

        xyz = points[:, :3]

        if points.shape[1] >= 4:
            intensity = points[:, 3]
        else:
            intensity = np.zeros(len(points))

        distance = np.linalg.norm(
            xyz,
            axis=1
        )

        points_camera = transform_points(
            xyz,
            T_camera_lidar
        )

        depth = points_camera[:, 2]

        valid = (
            np.isfinite(points_camera).all(axis=1)
            & np.isfinite(distance)
            & (depth >= self.min_depth)
            & (distance <= self.max_distance)
        )

        indices = np.flatnonzero(valid)

        camera_xyz = points_camera[indices]

        homogeneous = camera_xyz @ self.K.T

        pixels = (
            homogeneous[:, :2]
            / homogeneous[:, 2:3]
        )

        u = pixels[:, 0]
        v = pixels[:, 1]

        visible = (
            np.isfinite(pixels).all(axis=1)
            & (u >= 0)
            & (u < self.width)
            & (v >= 0)
            & (v < self.height)
        )

        indices = indices[visible]

        return ProjectionResult(
            pixels=pixels[visible],
            depth=depth[indices],
            distance=distance[indices],
            intensity=intensity[indices],
            indices=indices,
            points_camera=points_camera[indices]
        )
