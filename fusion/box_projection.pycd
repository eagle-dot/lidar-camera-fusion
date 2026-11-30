from dataclasses import dataclass

import numpy as np
import cv2

from perception.bounding_box import (
    BoundingBox3D,
    BOX_EDGES
)

from fusion.transformations import transform_points


@dataclass
class BoxProjectionResult:

    valid: bool

    bbox_xyxy: np.ndarray | None

    corners_camera: np.ndarray

    segments_image: list

    @property
    def area(self):

        if not self.valid:
            return 0.0

        x1, y1, x2, y2 = self.bbox_xyxy

        return float(
            (x2 - x1) * (y2 - y1)
        )


class BoundingBoxProjector:

    def __init__(
        self,
        intrinsic,
        image_width,
        image_height,
        near_plane=0.1
    ):

        self.K = np.asarray(
            intrinsic,
            dtype=np.float64
        )

        self.width = int(image_width)
        self.height = int(image_height)

        self.near_plane = float(near_plane)

        if self.K.shape != (3, 3):
            raise ValueError(
                "Intrinsic matrix must be 3x3"
            )

        if not np.isfinite(self.K).all():
            raise ValueError(
                "Non-finite intrinsic matrix"
            )

        if not np.allclose(
            self.K[2],
            [0, 0, 1]
        ):
            raise ValueError(
                "Expected pinhole camera intrinsics"
            )

        if self.K[0, 0] <= 0 or self.K[1, 1] <= 0:
            raise ValueError(
                "Invalid focal length"
            )

        if self.width < 2 or self.height < 2:
            raise ValueError(
                "Invalid image dimensions"
            )

        if (
            not np.isfinite(self.near_plane)
            or self.near_plane <= 0
        ):
            raise ValueError(
                "Invalid near plane"
            )

        self.image_polygon = np.array([

            [0, 0],

            [self.width - 1, 0],

            [self.width - 1, self.height - 1],

            [0, self.height - 1]

        ], dtype=np.float32)

    @staticmethod
    def ego_to_camera_transform(
        T_ego_camera,
        T_world_ego_lidar,
        T_world_ego_camera,
        compensate_motion=True
    ):

        T_camera_ego = np.linalg.inv(
            T_ego_camera
        )

        if not compensate_motion:

            return T_camera_ego

        return (

            T_camera_ego

            @ np.linalg.inv(
                T_world_ego_camera
            )

            @ T_world_ego_lidar
        )

    def clip_edge(self, a, b):

        a = np.asarray(
            a,
            dtype=np.float64
        ).copy()

        b = np.asarray(
            b,
            dtype=np.float64
        ).copy()

        za = a[2]
        zb = b[2]

        near = self.near_plane

        # Entire edge behind near plane.

        if za < near and zb < near:

            return None

        # Entire edge in front of near plane.

        if za >= near and zb >= near:

            return a, b

        # Edge intersects near plane.

        alpha = (
            (near - za)
            / (zb - za)
        )

        intersection = (
            a + alpha * (b - a)
        )

        intersection[2] = near

        if za < near:

            a = intersection

        else:

            b = intersection

        return a, b

    def project_points(self, points_camera):

        points_camera = np.asarray(
            points_camera,
            dtype=np.float64
        )

        if (
            points_camera.ndim != 2
            or points_camera.shape[1] != 3
        ):
            raise ValueError(
                "Expected Nx3 camera points"
            )

        if not np.isfinite(points_camera).all():
            raise ValueError(
                "Non-finite camera points"
            )

        if np.any(points_camera[:, 2] <= 0):
            raise ValueError(
                "Camera depth must be positive"
            )

        homogeneous = (
            points_camera @ self.K.T
        )

        return (
            homogeneous[:, :2]
            / homogeneous[:, 2:3]
        )

    def invalid_result(self, corners_camera):

        return BoxProjectionResult(

            valid=False,

            bbox_xyxy=None,

            corners_camera=corners_camera,

            segments_image=[]
        )

    def project_camera_corners(
        self,
        corners_camera
    ):

        corners_camera = np.asarray(
            corners_camera,
            dtype=np.float64
        )

        if corners_camera.shape != (8, 3):
            raise ValueError(
                "Expected eight 3D corners"
            )

        if not np.isfinite(corners_camera).all():
            raise ValueError(
                "Non-finite box coordinates"
            )

        projected_points = []
        projected_edges = []

        for i, j in BOX_EDGES:

            clipped = self.clip_edge(

                corners_camera[i],

                corners_camera[j]
            )

            if clipped is None:

                continue

            a, b = clipped

            pixels = self.project_points(
                np.vstack([a, b])
            )

            projected_points.extend(pixels)

            projected_edges.append(pixels)

        if not projected_points:

            return self.invalid_result(
                corners_camera
            )

        points = np.asarray(
            projected_points,
            dtype=np.float32
        )

        hull = cv2.convexHull(points)

        if len(hull) < 3:

            return self.invalid_result(
                corners_camera
            )

        # Intersect projected box silhouette
        # with the camera image rectangle.

        area, intersection = (
            cv2.intersectConvexConvex(

                hull,

                self.image_polygon
            )
        )

        if area <= 0 or intersection is None:

            return self.invalid_result(
                corners_camera
            )

        visible_points = (
            intersection.reshape(-1, 2)
        )

        minimum = visible_points.min(axis=0)
        maximum = visible_points.max(axis=0)

        bbox = np.array([

            minimum[0],

            minimum[1],

            maximum[0],

            maximum[1]

        ], dtype=np.float64)

        # Guard against small floating-point
        # errors at the image boundaries.

        bbox[[0, 2]] = np.clip(
            bbox[[0, 2]],
            0,
            self.width - 1
        )

        bbox[[1, 3]] = np.clip(
            bbox[[1, 3]],
            0,
            self.height - 1
        )

        if (
            bbox[2] <= bbox[0]
            or bbox[3] <= bbox[1]
        ):

            return self.invalid_result(
                corners_camera
            )

        # Clip projected wireframe edges.

        visible_segments = []

        rect = (
            0,
            0,
            self.width,
            self.height
        )

        for edge in projected_edges:

            a = tuple(
                np.rint(edge[0]).astype(int)
            )

            b = tuple(
                np.rint(edge[1]).astype(int)
            )

            visible, a, b = cv2.clipLine(

                rect,

                a,

                b
            )

            if visible:

                visible_segments.append(

                    np.array(
                        [a, b],
                        dtype=np.int32
                    )
                )

        return BoxProjectionResult(

            valid=True,

            bbox_xyxy=bbox,

            corners_camera=corners_camera,

            segments_image=visible_segments
        )

    def project_box(
        self,
        box: BoundingBox3D,
        T_camera_ego_lidar
    ):

        corners_camera = transform_points(

            box.corners(),

            T_camera_ego_lidar
        )

        return self.project_camera_corners(
            corners_camera
        )

    def project_boxes(
        self,
        boxes,
        T_camera_ego_lidar
    ):

        return [

            self.project_box(
                box,
                T_camera_ego_lidar
            )

            for box in boxes
        ]
