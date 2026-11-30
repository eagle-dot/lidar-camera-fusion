from dataclasses import dataclass
import time

import numpy as np
import open3d as o3d

from perception.bounding_box import BoundingBox3D
from perception.adaptive_dbscan import AdaptiveDBSCAN

from perception.vehicle_profile import (
    VehicleProfile,
    TRUCK_PROFILE
)

@dataclass
class DetectorConfig:

    roi_min: tuple = (0.0, -15.0, -1.5)
    roi_max: tuple = (60.0, 15.0, 4.0)

    voxel_size: float = 0.15

    ground_threshold: float = 0.20
    ground_iterations: int = 100

    ground_min_normal_z: float = 0.85
    ground_z_min: float = -1.0
    ground_z_max: float = 1.0

    dbscan_eps: float = 0.50
    dbscan_min_points: int = 5

    min_cluster_points: int = 10

    min_length: float = 1.5
    max_length: float = 7.0

    min_width: float = 0.7
    max_width: float = 3.0

    min_height: float = 0.6
    max_height: float = 3.0
    enable_truck_profile: bool = False
    dbscan_vertical_weight: float = 1.0
    dbscan_adaptive: bool = False
    dbscan_band_overlap: float = 2.0
    dbscan_min_shared_points: int = 3


@dataclass
class DetectionResult:

    boxes: list[BoundingBox3D]

    object_points: np.ndarray

    cluster_labels: np.ndarray

    ground_valid: bool

    ground_plane: np.ndarray | None

    counts: dict

    timings: dict


class LidarObjectDetector:

    def __init__(self, config=None):

        self.config = (
            config if config is not None
            else DetectorConfig()
        )

        self.roi_min = np.asarray(
            self.config.roi_min,
            dtype=np.float64
        )

        self.roi_max = np.asarray(
            self.config.roi_max,
            dtype=np.float64
        )

    def filter_roi(self, points):

        points = np.asarray(
            points,
            dtype=np.float64
        )

        if (
            points.ndim != 2
            or points.shape[1] < 3
        ):
            raise ValueError(
                "Expected Nx3 or NxM points"
            )

        xyz = points[:, :3]

        valid = (
            np.isfinite(xyz).all(axis=1)
            & np.all(
                xyz >= self.roi_min,
                axis=1
            )
            & np.all(
                xyz <= self.roi_max,
                axis=1
            )
        )

        return xyz[valid]

    def downsample(self, points):

        cloud = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(points)
        )

        return cloud.voxel_down_sample(
            self.config.voxel_size
        )

    def remove_ground(self, cloud):

        cfg = self.config

        if len(cloud.points) < 3:

            return cloud, None, False, 0

        plane, inliers = cloud.segment_plane(
            distance_threshold=cfg.ground_threshold,
            ransac_n=3,
            num_iterations=cfg.ground_iterations
        )

        plane = np.asarray(
            plane,
            dtype=np.float64
        )

        a, b, c, d = plane

        if abs(c) < cfg.ground_min_normal_z:

            return cloud, plane, False, 0

        ground_z = -d / c

        if not (
            cfg.ground_z_min
            < ground_z
            < cfg.ground_z_max
        ):

            return cloud, plane, False, 0

        objects = cloud.select_by_index(
            inliers,
            invert=True
        )

        return (
            objects,
            plane,
            True,
            len(inliers)
        )

    def cluster_objects(self, cloud):

        if len(cloud.points) == 0:

            return np.empty(
                0,
                dtype=np.int32
            )

        weight = self.config.dbscan_vertical_weight
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("Vertical weight must be in [0, 1]")

        if self.config.dbscan_adaptive:
            return AdaptiveDBSCAN(
                overlap=self.config.dbscan_band_overlap,
                min_points=self.config.dbscan_min_points,
                vertical_weight=weight,
                min_shared_points=self.config.dbscan_min_shared_points
            ).fit_predict(np.asarray(cloud.points))

        clustering_cloud = cloud
        if weight != 1.0:
            scaled = np.asarray(cloud.points).copy()
            scaled[:, 2] *= weight
            clustering_cloud = o3d.geometry.PointCloud(
                o3d.utility.Vector3dVector(scaled)
            )

        return np.asarray(

            clustering_cloud.cluster_dbscan(
                eps=self.config.dbscan_eps,
                min_points=(
                    self.config.dbscan_min_points
                ),
                print_progress=False
            ),

            dtype=np.int32
        )


    def get_vehicle_profiles(self):

        cfg = self.config

        standard = VehicleProfile(

            name="standard",

            min_length=cfg.min_length,
            max_length=cfg.max_length,

            min_width=cfg.min_width,
            max_width=cfg.max_width,

            min_height=cfg.min_height,
            max_height=cfg.max_height,

            min_points=cfg.min_cluster_points
        )

        profiles = [standard]

        if cfg.enable_truck_profile:

            profiles.append(TRUCK_PROFILE)

        return profiles

    def matching_profiles(self, box):

        return [

            profile.name

            for profile in self.get_vehicle_profiles()

            if profile.matches(box)
        ]

    def is_vehicle_candidate(self, box):

        return bool(
            self.matching_profiles(box)
        )

    def estimate_boxes(self, points, labels):

        boxes = []

        for label in np.unique(labels):

            if label < 0:
                continue

            cluster = points[labels == label]

            if (
                len(cluster)
                < self.config.min_cluster_points
            ):
                continue

            try:

                box = BoundingBox3D.from_points(
                    cluster
                )

            except ValueError:

                # Degenerate clusters cannot form
                # a valid 3D bounding box.

                continue

            if self.is_vehicle_candidate(box):

                boxes.append(box)

        return boxes

    def detect(self, points):

        t0 = time.perf_counter()

        roi_points = self.filter_roi(points)

        t1 = time.perf_counter()

        cloud = self.downsample(roi_points)

        t2 = time.perf_counter()

        (
            objects,
            plane,
            ground_valid,
            ground_count
        ) = self.remove_ground(cloud)

        object_points = np.asarray(
            objects.points
        ).copy()

        t3 = time.perf_counter()

        if ground_valid:

            labels = self.cluster_objects(
                objects
            )

        else:

            labels = np.full(
                len(object_points),
                -1,
                dtype=np.int32
            )

        t4 = time.perf_counter()

        boxes = self.estimate_boxes(
            object_points,
            labels
        )

        t5 = time.perf_counter()

        counts = {

            "input": len(points),

            "roi": len(roi_points),

            "downsampled": len(cloud.points),

            "ground": ground_count,

            "objects": len(object_points),

            "clusters": len(
                np.unique(labels[labels >= 0])
            ),

            "noise": (
                int(np.count_nonzero(labels < 0))
                if ground_valid else 0
            ),

            "detections": len(boxes)
        }

        timings = {

            "roi_ms": (t1 - t0) * 1000,

            "voxel_ms": (t2 - t1) * 1000,

            "ground_ms": (t3 - t2) * 1000,

            "clustering_ms": (t4 - t3) * 1000,

            "bounding_box_ms": (t5 - t4) * 1000,

            "total_ms": (t5 - t0) * 1000
        }

        return DetectionResult(

            boxes=boxes,

            object_points=object_points,

            cluster_labels=labels,

            ground_valid=ground_valid,

            ground_plane=plane,

            counts=counts,

            timings=timings
        )
