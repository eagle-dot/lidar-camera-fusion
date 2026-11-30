import numpy as np

from perception.bounding_box import (
    BoundingBox3D,
    BOX_EDGES
)


def test_axis_aligned_box():

    box = BoundingBox3D(
        center=[20, 0, 0.75],
        length=4.5,
        width=1.8,
        height=1.5,
        yaw=0.0
    )

    expected = np.array([

        [22.25,  0.9, 0.0],
        [17.75,  0.9, 0.0],
        [17.75, -0.9, 0.0],
        [22.25, -0.9, 0.0],

        [22.25,  0.9, 1.5],
        [17.75,  0.9, 1.5],
        [17.75, -0.9, 1.5],
        [22.25, -0.9, 1.5]
    ])

    np.testing.assert_allclose(
        box.corners(),
        expected
    )

    np.testing.assert_allclose(
        box.volume,
        12.15
    )

    np.testing.assert_allclose(
        box.corners().mean(axis=0),
        box.center
    )

    print("Axis-aligned box: PASS")

    print("Corners:")
    print(box.corners())

    print("Volume:", box.volume)


def test_rotated_box():

    box = BoundingBox3D(
        center=[20, 3, 0.75],
        length=4.5,
        width=1.8,
        height=1.5,
        yaw=np.deg2rad(30)
    )

    corners = box.corners()

    np.testing.assert_allclose(
        corners.mean(axis=0),
        box.center
    )

    np.testing.assert_allclose(
        np.linalg.norm(
            corners[0] - corners[1]
        ),
        box.length
    )

    np.testing.assert_allclose(
        np.linalg.norm(
            corners[1] - corners[2]
        ),
        box.width
    )

    np.testing.assert_allclose(
        np.linalg.norm(
            corners[0] - corners[4]
        ),
        box.height
    )

    R = box.rotation_matrix()

    np.testing.assert_allclose(
        R.T @ R,
        np.eye(3),
        atol=1e-12
    )

    np.testing.assert_allclose(
        np.linalg.det(R),
        1.0
    )

    print("\nRotated box: PASS")


def test_pca_estimation():

    true_box = BoundingBox3D(
        center=[20, 3, 0.75],
        length=4.5,
        width=1.8,
        height=1.5,
        yaw=np.deg2rad(30)
    )

    # Create a symmetric synthetic point
    # cloud with known exact dimensions.

    x = np.linspace(-2.25, 2.25, 21)
    y = np.linspace(-0.9, 0.9, 11)
    z = np.linspace(-0.75, 0.75, 7)

    X, Y, Z = np.meshgrid(
        x, y, z,
        indexing="ij"
    )

    local = np.column_stack((
        X.ravel(),
        Y.ravel(),
        Z.ravel()
    ))

    points = (
        local
        @ true_box.rotation_matrix().T
        + true_box.center
    )

    estimated = BoundingBox3D.from_points(
        points
    )

    np.testing.assert_allclose(
        estimated.center,
        true_box.center,
        atol=1e-10
    )

    np.testing.assert_allclose(
        estimated.dimensions,
        true_box.dimensions,
        atol=1e-10
    )

    # PCA orientation is ambiguous by pi.

    yaw_error = (
        (
            estimated.yaw
            - true_box.yaw
            + np.pi / 2
        )
        % np.pi
        - np.pi / 2
    )

    np.testing.assert_allclose(
        yaw_error,
        0.0,
        atol=1e-10
    )

    assert estimated.num_points == len(points)

    print("\nPCA estimation: PASS")

    print("Input points:", len(points))

    print("Estimated center:",
          estimated.center)

    print("Estimated dimensions:",
          estimated.dimensions)

    print("Estimated yaw:",
          np.rad2deg(estimated.yaw))

    print("Estimated volume:",
          estimated.volume)


def test_point_containment():

    rng = np.random.default_rng(42)

    points = rng.uniform(
        low=[-2.25, -0.9, -0.75],
        high=[2.25, 0.9, 0.75],
        size=(1000, 3)
    )

    box = BoundingBox3D.from_points(
        points
    )

    local = (
        (points - box.center)
        @ box.rotation_matrix()
    )

    half = box.dimensions / 2

    assert np.all(
        np.abs(local) <= half + 1e-10
    )

    print("\nPoint containment: PASS")


def test_invalid_input():

    invalid_dimensions = [
        [0, 1, 1],
        [-1, 1, 1],
        [np.nan, 1, 1],
        [np.inf, 1, 1]
    ]

    for length, width, height in invalid_dimensions:

        try:

            BoundingBox3D(
                center=[0, 0, 0],
                length=length,
                width=width,
                height=height,
                yaw=0
            )

        except ValueError:

            continue

        raise AssertionError(
            "Invalid dimensions accepted"
        )

    print("\nInvalid input: PASS")


def test_edges():

    assert len(BOX_EDGES) == 12

    counts = np.zeros(
        8,
        dtype=int
    )

    for i, j in BOX_EDGES:

        assert 0 <= i < 8
        assert 0 <= j < 8
        assert i != j

        counts[i] += 1
        counts[j] += 1

    np.testing.assert_array_equal(
        counts,
        np.full(8, 3)
    )

    print("\nBox edges: PASS")


def main():

    test_axis_aligned_box()

    test_rotated_box()

    test_pca_estimation()

    test_point_containment()

    test_invalid_input()

    test_edges()

    print("\nBoundingBox3D tests: COMPLETE")


if __name__ == "__main__":

    main()
