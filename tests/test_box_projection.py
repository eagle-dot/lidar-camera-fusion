from pathlib import Path

import numpy as np
import cv2

from perception.bounding_box import BoundingBox3D

from fusion.box_projection import (
    BoundingBoxProjector
)

from fusion.transformations import transform_points

from visualization.box_overlay import BoxOverlay


K = np.array([

    [1200, 0, 800],

    [0, 1200, 450],

    [0, 0, 1]

], dtype=np.float64)


T_CAMERA_EGO = np.array([

    [0, -1, 0, 0],

    [0, 0, -1, 1.5],

    [1, 0, 0, 0],

    [0, 0, 0, 1]

], dtype=np.float64)


def create_projector():

    return BoundingBoxProjector(

        intrinsic=K,

        image_width=1600,

        image_height=900,

        near_plane=0.1
    )


def create_box(
    center=(20, 0, 0.75),
    yaw=0.0
):

    return BoundingBox3D(

        center=center,

        length=4.5,

        width=1.8,

        height=1.5,

        yaw=yaw,

        num_points=100
    )


def test_point_projection():

    projector = create_projector()

    points = np.array([

        [0, 0, 20],

        [2, 1, 20],

        [-2, -1, 20]
    ])

    expected = np.array([

        [800, 450],

        [920, 510],

        [680, 390]
    ])

    pixels = projector.project_points(
        points
    )

    np.testing.assert_allclose(
        pixels,
        expected
    )

    print("Point projection: PASS")


def test_box_projection():

    projector = create_projector()

    box = create_box()

    result = projector.project_box(

        box,

        T_CAMERA_EGO
    )

    assert result.valid

    expected = np.array([

        800 - 1200 * 0.9 / 17.75,

        450,

        800 + 1200 * 0.9 / 17.75,

        450 + 1200 * 1.5 / 17.75
    ])

    np.testing.assert_allclose(

        result.bbox_xyxy,

        expected,

        atol=1e-3
    )

    assert len(result.segments_image) == 12

    print("\n3D box projection: PASS")

    print("Camera corners:")

    print(result.corners_camera)

    print("2D bounding box:")

    print(result.bbox_xyxy)

    print("Visible edges:",
          len(result.segments_image))

    print("2D area:", result.area)


def test_ego_motion():

    projector = create_projector()

    T_ego_camera = np.linalg.inv(
        T_CAMERA_EGO
    )

    G_lidar = np.eye(4)

    G_camera = np.eye(4)

    # Ego moves forward by 0.5 meters.

    G_camera[0, 3] = 0.5

    T_static = (
        projector.ego_to_camera_transform(

            T_ego_camera,

            G_lidar,

            G_camera,

            compensate_motion=False
        )
    )

    T_comp = (
        projector.ego_to_camera_transform(

            T_ego_camera,

            G_lidar,

            G_camera,

            compensate_motion=True
        )
    )

    point = np.array([
        [20, 0, 1.5]
    ])

    static = transform_points(
        point,
        T_static
    )

    compensated = transform_points(
        point,
        T_comp
    )

    np.testing.assert_allclose(

        static,

        [[0, 0, 20]]
    )

    np.testing.assert_allclose(

        compensated,

        [[0, 0, 19.5]]
    )

    box = create_box()

    static_box = projector.project_box(
        box,
        T_static
    )

    comp_box = projector.project_box(
        box,
        T_comp
    )

    assert static_box.valid
    assert comp_box.valid

    assert comp_box.area > static_box.area

    print("\nEgo-motion compensation: PASS")

    print("Static camera point:", static)

    print("Compensated camera point:",
          compensated)

    print("Static box area:",
          static_box.area)

    print("Compensated box area:",
          comp_box.area)


def test_near_plane_clipping():

    projector = create_projector()

    a = np.array([1, 0, -1])

    b = np.array([1, 0, 2])

    clipped = projector.clip_edge(a, b)

    assert clipped is not None

    p, q = clipped

    np.testing.assert_allclose(

        p,

        [1, 0, 0.1]
    )

    np.testing.assert_allclose(

        q,

        b
    )

    # Test reverse edge direction.

    q2, p2 = projector.clip_edge(b, a)

    np.testing.assert_allclose(p2, p)

    np.testing.assert_allclose(q2, q)

    # Entire edge behind the camera.

    assert projector.clip_edge(

        [0, 0, -2],

        [1, 0, -1]

    ) is None

    print("\nNear-plane clipping: PASS")


def test_visibility():

    projector = create_projector()

    cases = [

        (
            "Fully visible",
            (20, 0, 0.75),
            True
        ),

        (
            "Behind camera",
            (-20, 0, 0.75),
            False
        ),

        (
            "Outside image",
            (20, 100, 0.75),
            False
        ),

        (
            "Partially outside image",
            (20, 13, 0.75),
            True
        ),

        (
            "Crossing near plane",
            (0.5, 0, 0.75),
            True
        )
    ]

    print("\n=== Visibility tests ===")

    for name, center, expected in cases:

        box = create_box(center=center)

        result = projector.project_box(

            box,

            T_CAMERA_EGO
        )

        assert result.valid == expected, name

        if result.valid:

            x1, y1, x2, y2 = (
                result.bbox_xyxy
            )

            assert 0 <= x1 < x2 <= 1599

            assert 0 <= y1 < y2 <= 899

            for segment in result.segments_image:

                assert np.all(
                    segment[:, 0] >= 0
                )

                assert np.all(
                    segment[:, 0] < 1600
                )

                assert np.all(
                    segment[:, 1] >= 0
                )

                assert np.all(
                    segment[:, 1] < 900
                )

        print(
            f"{name:25s}: PASS "
            f"(valid={result.valid})"
        )


def test_image_inside_hull():

    projector = create_projector()

    # A very large box whose projected
    # silhouette surrounds the image.

    box = BoundingBox3D(

        center=[5, 0, 1.5],

        length=2,

        width=20,

        height=20,

        yaw=0
    )

    result = projector.project_box(

        box,

        T_CAMERA_EGO
    )

    assert result.valid

    np.testing.assert_allclose(

        result.bbox_xyxy,

        [0, 0, 1599, 899],

        atol=1e-3
    )

    print("\nImage inside projected hull: PASS")


def test_multiple_boxes():

    projector = create_projector()

    boxes = [

        create_box(
            center=(12, -3, 0.75)
        ),

        create_box(
            center=(20, 0, 0.75),
            yaw=np.deg2rad(30)
        ),

        create_box(
            center=(35, 5, 0.75),
            yaw=np.deg2rad(-20)
        )
    ]

    results = projector.project_boxes(

        boxes,

        T_CAMERA_EGO
    )

    assert len(results) == len(boxes)

    assert all(r.valid for r in results)

    print("\nMultiple box projection: PASS")

    return boxes, results


def save_visualization(boxes, results):

    image = np.full(

        (900, 1600, 3),

        35,

        dtype=np.uint8
    )

    # Synthetic horizon.

    cv2.line(

        image,

        (0, 450),

        (1599, 450),

        (100, 100, 100),

        1
    )

    overlay = BoxOverlay()

    output = overlay.draw(

        image,

        boxes,

        results
    )

    directory = Path(
        "output/synthetic_box_projection"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    path = directory / "boxes.jpg"

    if not cv2.imwrite(str(path), output):

        raise RuntimeError(
            f"Failed to save {path}"
        )

    print("\nVisualization:", path)


def main():

    test_point_projection()

    test_box_projection()

    test_ego_motion()

    test_near_plane_clipping()

    test_visibility()

    test_image_inside_hull()

    boxes, results = test_multiple_boxes()

    save_visualization(boxes, results)

    print("\nBoundingBoxProjector tests: COMPLETE")


if __name__ == "__main__":

    main()
