import numpy as np
import open3d as o3d

from perception.bounding_box import BoundingBox3D

from perception.lidar_detector import (
    LidarObjectDetector
)


def create_ground(rng):

    n = 20000

    return np.column_stack((

        rng.uniform(0, 60, n),

        rng.uniform(-15, 15, n),

        rng.normal(0, 0.015, n)
    ))


def create_vehicle(rng, box, n=2500):

    local = rng.uniform(

        low=-box.dimensions / 2,

        high=box.dimensions / 2,

        size=(n, 3)
    )

    return (

        local @ box.rotation_matrix().T

        + box.center
    )


def create_test_scene():

    rng = np.random.default_rng(42)

    truth = [

        BoundingBox3D(
            center=[15, 0, 0.85],
            length=4.5,
            width=1.8,
            height=1.5,
            yaw=0.0
        ),

        BoundingBox3D(
            center=[30, 6, 0.90],
            length=4.8,
            width=2.0,
            height=1.6,
            yaw=np.deg2rad(30)
        ),

        BoundingBox3D(
            center=[45, -5, 0.95],
            length=5.0,
            width=2.1,
            height=1.7,
            yaw=np.deg2rad(-20)
        )
    ]

    clouds = [create_ground(rng)]

    for box in truth:

        clouds.append(
            create_vehicle(rng, box)
        )

    small_object = BoundingBox3D(

        center=[25, -8, 0.45],

        length=0.5,

        width=0.5,

        height=0.7,

        yaw=0
    )

    clouds.append(

        create_vehicle(
            rng,
            small_object,
            n=300
        )
    )

    points = np.vstack(clouds)

    rng.shuffle(points)

    return points, truth


def test_synthetic_scene():

    o3d.utility.random.seed(42)

    points, truth = create_test_scene()

    detector = LidarObjectDetector()

    result = detector.detect(points)

    print("=== Detection counts ===")

    for key, value in result.counts.items():

        print(f"{key:18s}: {value}")

    print("\n=== Ground plane ===")

    print("Valid:", result.ground_valid)

    print("Plane:", result.ground_plane)

    assert result.ground_valid

    assert len(result.boxes) == len(truth), (
        f"Expected {len(truth)} vehicles, "
        f"detected {len(result.boxes)}"
    )

    estimated = sorted(

        result.boxes,

        key=lambda box: box.center[0]
    )

    print("\n=== Detected vehicles ===")

    for i, (box, gt) in enumerate(
        zip(estimated, truth)
    ):

        center_error = np.linalg.norm(
            box.center - gt.center
        )

        dimension_error = np.abs(
            box.dimensions - gt.dimensions
        )

        yaw_error = (

            (
                box.yaw
                - gt.yaw
                + np.pi / 2
            )

            % np.pi

            - np.pi / 2
        )

        yaw_error_deg = abs(
            np.rad2deg(yaw_error)
        )

        print(f"\nVehicle {i + 1}")

        print("Center:", box.center)

        print("Dimensions:", box.dimensions)

        print("Yaw:", np.rad2deg(box.yaw))

        print("Points:", box.num_points)

        print(
            "Center error:",
            center_error
        )

        print(
            "Dimension error:",
            dimension_error
        )

        print(
            "Yaw error:",
            yaw_error_deg
        )

        assert center_error < 0.35

        assert np.all(
            dimension_error < 0.60
        )

        assert yaw_error_deg < 10.0

    print("\n=== Processing times ===")

    for key, value in result.timings.items():

        print(f"{key:20s}: {value:.3f} ms")

    print("\nSynthetic scene: PASS")


def test_empty_cloud():

    detector = LidarObjectDetector()

    points = np.empty((0, 3))

    result = detector.detect(points)

    assert len(result.boxes) == 0

    assert not result.ground_valid

    assert len(result.object_points) == 0

    print("\nEmpty cloud: PASS")


def test_roi_filter():

    detector = LidarObjectDetector()

    points = np.array([

        [10, 0, 0],

        [30, 5, 1],

        [-10, 0, 0],

        [70, 0, 0],

        [10, 20, 0],

        [10, 0, 5],

        [np.nan, 0, 0]
    ])

    filtered = detector.filter_roi(points)

    np.testing.assert_allclose(

        filtered,

        [
            [10, 0, 0],
            [30, 5, 1]
        ]
    )

    print("\nROI filtering: PASS")


def test_ground_only():

    rng = np.random.default_rng(42)

    points = create_ground(rng)

    detector = LidarObjectDetector()

    result = detector.detect(points)

    assert result.ground_valid

    assert len(result.boxes) == 0

    print("\nGround-only scene: PASS")


def main():

    test_synthetic_scene()

    test_empty_cloud()

    test_roi_filter()

    test_ground_only()

    print("\nLidarObjectDetector tests: COMPLETE")


if __name__ == "__main__":

    main()
