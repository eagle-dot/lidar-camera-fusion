import numpy as np

from fusion.projection import LidarCameraProjector

from fusion.transformations import (
    transform_points,
    lidar_to_camera_transform
)


def test_projection():

    K = np.array([
        [1200,    0, 800],
        [   0, 1200, 450],
        [   0,    0,   1]
    ], dtype=np.float64)

    points = np.array([
        [0, 0, 20, 100],
        [2, 1, 20, 150],
        [-2, -1, 20, 200],
        [0, 0, -10, 50],
        [100, 0, 10, 50],
        [0, 0, 100, 50]
    ], dtype=np.float64)

    projector = LidarCameraProjector(
        intrinsic=K,
        image_width=1600,
        image_height=900,
        max_distance=60
    )

    result = projector.project(
        points,
        np.eye(4)
    )

    expected = np.array([
        [800, 450],
        [920, 510],
        [680, 390]
    ])

    np.testing.assert_allclose(
        result.pixels,
        expected
    )

    np.testing.assert_array_equal(
        result.indices,
        [0, 1, 2]
    )

    print("Projected pixels:")
    print(result.pixels)

    print("Projection test: PASS")


def test_motion_compensation():

    T_ego_lidar = np.eye(4)
    T_ego_camera = np.eye(4)

    T_world_ego_lidar = np.eye(4)
    T_world_ego_camera = np.eye(4)

    # Camera ego pose moved forward by 0.5 m.
    T_world_ego_camera[2, 3] = 0.5

    T = lidar_to_camera_transform(
        T_ego_lidar,
        T_world_ego_lidar,
        T_ego_camera,
        T_world_ego_camera,
        compensate_motion=True
    )

    points = np.array([
        [0.0, 0.0, 20.0]
    ])

    result = transform_points(points, T)

    np.testing.assert_allclose(
        result,
        [[0.0, 0.0, 19.5]]
    )

    print("Motion-compensated point:")
    print(result)

    print("Motion compensation test: PASS")


def main():

    test_projection()

    test_motion_compensation()

    print()
    print("All projection tests: PASS")


if __name__ == "__main__":
    main()
