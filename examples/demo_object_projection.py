import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from datasets.nuscenes_dataset import NuScenesDataset
from datasets.nuscenes_camera_dataset import NuScenesCameraDataset

from fusion.transformations import (
    transform_points,
    lidar_to_camera_transform
)

from fusion.projection import LidarCameraProjector
from fusion.box_projection import BoundingBoxProjector

from perception.lidar_detector import (
    DetectorConfig,
    LidarObjectDetector
)

from visualization.camera_overlay import CameraOverlay
from visualization.box_overlay import BoxOverlay


# ============================================================
# Timestamp synchronization
# ============================================================

def find_nearest(timestamps, timestamp):

    index = np.searchsorted(timestamps, timestamp)

    if index == 0:
        return 0

    if index == len(timestamps):
        return len(timestamps) - 1

    previous = index - 1

    if (
        timestamp - timestamps[previous]
        <= timestamps[index] - timestamp
    ):
        return previous

    return index


# ============================================================
# Visualization utilities
# ============================================================

def draw_text(image, lines):

    for i, text in enumerate(lines):

        position = (20, 35 + i * 30)

        cv2.putText(
            image,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA
        )

        cv2.putText(
            image,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return image


def save_image(path, image):

    if not cv2.imwrite(str(path), image):

        raise RuntimeError(
            f"Failed to save {path}"
        )

    print("Saved:", path)


def create_comparison(
    original,
    points,
    boxes,
    combined
):

    panels = [
        ("Original camera", original),
        ("Projected LiDAR points", points),
        ("LiDAR-derived 3D boxes", boxes),
        ("Combined visualization", combined)
    ]

    images = []

    for title, image in panels:

        panel = cv2.resize(
            image,
            (960, 540),
            interpolation=cv2.INTER_AREA
        )

        draw_text(panel, [title])

        images.append(panel)

    return np.vstack((
        np.hstack(images[:2]),
        np.hstack(images[2:])
    ))


# ============================================================
# Integrated LiDAR-camera processing
# ============================================================

def process_frame(
    lidar,
    camera,
    detector,
    max_distance=60.0,
    compensate_motion=True
):

    timings = {}

    start = time.perf_counter()

    image = camera.image

    height, width = image.shape[:2]

    # --------------------------------------------------------
    # 1. Coordinate transformations
    # --------------------------------------------------------

    t0 = time.perf_counter()

    T_camera_lidar = lidar_to_camera_transform(
        lidar.T_ego_lidar,
        lidar.T_world_ego,
        camera.T_ego_camera,
        camera.T_world_ego,
        compensate_motion=compensate_motion
    )

    T_camera_ego = (
        BoundingBoxProjector.ego_to_camera_transform(
            camera.T_ego_camera,
            lidar.T_world_ego,
            camera.T_world_ego,
            compensate_motion=compensate_motion
        )
    )

    # Verify transformation consistency.

    np.testing.assert_allclose(
        T_camera_lidar,
        T_camera_ego @ lidar.T_ego_lidar,
        atol=1e-9
    )

    # Transform raw LiDAR points into ego coordinates
    # for geometric object detection.

    points_ego = transform_points(
        lidar.points[:, :3],
        lidar.T_ego_lidar
    )

    timings["transform_ms"] = (
        time.perf_counter() - t0
    ) * 1000

    # --------------------------------------------------------
    # 2. LiDAR object detection
    # --------------------------------------------------------

    t0 = time.perf_counter()

    detection = detector.detect(points_ego)

    timings["detection_ms"] = (
        time.perf_counter() - t0
    ) * 1000

    # --------------------------------------------------------
    # 3. Raw LiDAR point projection
    # --------------------------------------------------------

    t0 = time.perf_counter()

    point_projector = LidarCameraProjector(
        intrinsic=camera.intrinsic,
        image_width=width,
        image_height=height,
        max_distance=max_distance
    )

    point_result = point_projector.project(
        lidar.points,
        T_camera_lidar
    )

    timings["point_projection_ms"] = (
        time.perf_counter() - t0
    ) * 1000

    # --------------------------------------------------------
    # 4. 3D bounding box projection
    # --------------------------------------------------------

    t0 = time.perf_counter()

    box_projector = BoundingBoxProjector(
        intrinsic=camera.intrinsic,
        image_width=width,
        image_height=height,
        near_plane=0.1
    )

    box_results = box_projector.project_boxes(
        detection.boxes,
        T_camera_ego
    )

    timings["box_projection_ms"] = (
        time.perf_counter() - t0
    ) * 1000

    visible_boxes = sum(
        result.valid
        for result in box_results
    )

    # --------------------------------------------------------
    # 5. Visualization
    # --------------------------------------------------------

    t0 = time.perf_counter()

    point_overlay = CameraOverlay(
        color_mode="depth",
        max_distance=max_distance,
        radius=2
    )

    box_overlay = BoxOverlay(
        color=(0, 255, 0),
        thickness=2,
        draw_2d=True,
        draw_labels=True
    )

    # Raw LiDAR points only.

    points_image = point_overlay.draw(
        image,
        point_result
    )

    # Bounding boxes only.

    boxes_image = box_overlay.draw(
        image,
        detection.boxes,
        box_results
    )

    # Raw LiDAR points and bounding boxes.

    combined_image = box_overlay.draw(
        points_image,
        detection.boxes,
        box_results
    )

    timings["rendering_ms"] = (
        time.perf_counter() - t0
    ) * 1000

    timings["total_ms"] = (
        time.perf_counter() - start
    ) * 1000

    return {
        "original": image,
        "points_image": points_image,
        "boxes_image": boxes_image,
        "combined_image": combined_image,
        "point_result": point_result,
        "detection": detection,
        "box_results": box_results,
        "visible_boxes": visible_boxes,
        "timings": timings
    }


# ============================================================
# Print detection and performance results
# ============================================================

def print_results(result, detector):

    detection = result["detection"]

    print("\n=== Detection counts ===")

    for name, value in detection.counts.items():

        print(f"{name:22s}: {value}")

    print("\nGround valid:", detection.ground_valid)

    print("Ground plane:", detection.ground_plane)

    print("\n=== Projection counts ===")

    print(
        "Visible LiDAR points:",
        len(result["point_result"])
    )

    print(
        "Detected 3D boxes:",
        len(detection.boxes)
    )

    print(
        "Visible 3D boxes:",
        result["visible_boxes"]
    )

    # --------------------------------------------------------
    # Vehicle profile statistics
    # --------------------------------------------------------

    profiles = detector.get_vehicle_profiles()

    profile_counts = {
        profile.name: 0
        for profile in profiles
    }

    visible_profile_counts = {
        profile.name: 0
        for profile in profiles
    }

    print("\n=== Detected objects ===")

    for i, (box, projection) in enumerate(
        zip(
            detection.boxes,
            result["box_results"]
        )
    ):

        matching_profiles = detector.matching_profiles(box)

        for profile_name in matching_profiles:

            profile_counts[profile_name] += 1

            if projection.valid:

                visible_profile_counts[profile_name] += 1

        print(f"\nObject #{i}")

        print(
            "Center:",
            np.round(box.center, 3)
        )

        print(
            "Dimensions:",
            np.round(box.dimensions, 3)
        )

        print(
            "Yaw:",
            f"{np.rad2deg(box.yaw):.2f} deg"
        )

        print(
            "Distance:",
            f"{box.distance:.2f} m"
        )

        print("Points:", box.num_points)

        print("Profiles:", matching_profiles)

        print("Visible:", projection.valid)

        if projection.valid:

            print(
                "2D box:",
                np.round(
                    projection.bbox_xyxy,
                    2
                )
            )

    print("\n=== Vehicle profile summary ===")

    for profile_name in profile_counts:

        print(
            f"{profile_name:12s}: "
            f"matched={profile_counts[profile_name]}, "
            f"visible={visible_profile_counts[profile_name]}"
        )

    print(
        "Note: one object may match multiple profiles."
    )

    # --------------------------------------------------------
    # Detector stage performance
    # --------------------------------------------------------

    print("\n=== Detector stage timings ===")

    for name, value in detection.timings.items():

        print(
            f"{name:22s}: {value:.3f} ms"
        )

    # --------------------------------------------------------
    # Integrated pipeline performance
    # --------------------------------------------------------

    print("\n=== Integrated pipeline timings ===")

    for name, value in result["timings"].items():

        print(
            f"{name:22s}: {value:.3f} ms"
        )


# ============================================================
# Command-line arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Project raw LiDAR points and LiDAR-derived "
            "3D bounding boxes onto a nuScenes camera image."
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--scene",
        type=int,
        default=0
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=0
    )

    parser.add_argument(
        "--camera",
        default="CAM_FRONT"
    )

    parser.add_argument(
        "--max-distance",
        type=float,
        default=60.0
    )

    parser.add_argument(
        "--max-offset-ms",
        type=float,
        default=50.0
    )

    parser.add_argument(
        "--no-motion-compensation",
        action="store_true"
    )

    # New option for v0.4.5C.1.

    parser.add_argument(
        "--enable-truck-profile",
        action="store_true",
        help="Enable extended truck detection profile"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/object_projection")
    )

    parser.add_argument("--vertical-weight", type=float, default=1.0)
    parser.add_argument("--adaptive-dbscan", action="store_true")
    parser.add_argument("--band-overlap", type=float, default=2.0)
    parser.add_argument("--min-shared-points", type=int, default=3)
    return parser.parse_args()


# ============================================================
# Main application
# ============================================================

def main():

    args = parse_args()
    if not 0 <= args.vertical_weight <= 1:
        raise ValueError("Vertical weight must be in [0, 1]")
    print("Vertical weight:", args.vertical_weight)
    print("Adaptive DBSCAN:", args.adaptive_dbscan)
    print("Band overlap:", args.band_overlap)
    print("Min shared points:", args.min_shared_points)

    if args.max_distance <= 0:

        raise ValueError(
            "Maximum distance must be positive"
        )

    if args.max_offset_ms < 0:

        raise ValueError(
            "Maximum timestamp offset cannot be negative"
        )

    cv2.setNumThreads(4)

    o3d.utility.random.seed(42)

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------

    lidar_dataset = NuScenesDataset(
        args.dataset,
        scene_index=args.scene
    )

    camera_dataset = NuScenesCameraDataset(
        args.dataset,
        scene_index=args.scene,
        channel=args.camera
    )

    if not 0 <= args.frame < len(camera_dataset):

        raise ValueError(
            "Invalid camera frame index"
        )

    lidar_timestamps = np.array(
        [
            int(record["timestamp"])
            for record in lidar_dataset.records
        ],
        dtype=np.int64
    )

    if not len(lidar_timestamps):

        raise RuntimeError(
            "No LiDAR frames"
        )

    if not np.all(
        np.diff(lidar_timestamps) > 0
    ):

        raise RuntimeError(
            "LiDAR timestamps not increasing"
        )

    # --------------------------------------------------------
    # 2. Timestamp synchronization
    # --------------------------------------------------------

    camera = camera_dataset[args.frame]

    lidar_index = find_nearest(
        lidar_timestamps,
        camera.timestamp_us
    )

    offset_ms = (
        lidar_timestamps[lidar_index]
        - camera.timestamp_us
    ) / 1000.0

    if abs(offset_ms) > args.max_offset_ms:

        raise RuntimeError(
            f"Timestamp offset too large: "
            f"{offset_ms:.3f} ms"
        )

    lidar = lidar_dataset[lidar_index]

    compensate = (
        not args.no_motion_compensation
    )

    scene_name = lidar_dataset.scene["name"]

    # --------------------------------------------------------
    # 3. Configure LiDAR detector
    # --------------------------------------------------------

    detector_config = DetectorConfig(
        enable_truck_profile=args.enable_truck_profile,
        dbscan_vertical_weight=args.vertical_weight,
        dbscan_adaptive=args.adaptive_dbscan,
        dbscan_band_overlap=args.band_overlap,
        dbscan_min_shared_points=args.min_shared_points
    )

    detector = LidarObjectDetector(
        detector_config
    )

    profile_names = [
        profile.name
        for profile in detector.get_vehicle_profiles()
    ]

    # --------------------------------------------------------
    # 4. Print frame information
    # --------------------------------------------------------

    print("=== Frame information ===")

    print("Scene:", scene_name)

    print("Camera:", args.camera)

    print("Camera index:", args.frame)

    print("LiDAR index:", lidar_index)

    print(
        "Timestamp offset:",
        f"{offset_ms:+.3f} ms"
    )

    print(
        "Motion compensation:",
        compensate
    )

    print(
        "LiDAR points:",
        len(lidar.points)
    )

    print(
        "Image shape:",
        camera.image.shape
    )

    print(
        "Truck profile enabled:",
        args.enable_truck_profile
    )

    print(
        "Vehicle profiles:",
        profile_names
    )

    # --------------------------------------------------------
    # 5. Integrated processing
    # --------------------------------------------------------

    result = process_frame(
        lidar,
        camera,
        detector,
        max_distance=args.max_distance,
        compensate_motion=compensate
    )

    print_results(result, detector)

    # --------------------------------------------------------
    # 6. Add visualization information
    # --------------------------------------------------------

    draw_text(
        result["combined_image"],
        [
            f"{scene_name} | {args.camera}",

            f"Camera {args.frame} "
            f"LiDAR {lidar_index} "
            f"dt={offset_ms:+.2f}ms",

            f"Points: {len(result['point_result'])}",

            f"Boxes: {result['visible_boxes']}/"
            f"{len(result['detection'].boxes)}",

            f"Ego compensation: {compensate}",

            f"Profiles: {', '.join(profile_names)}"
        ]
    )

    # --------------------------------------------------------
    # 7. Save individual images
    # --------------------------------------------------------

    save_image(
        args.output / "original.jpg",
        result["original"]
    )

    save_image(
        args.output / "points.jpg",
        result["points_image"]
    )

    save_image(
        args.output / "boxes.jpg",
        result["boxes_image"]
    )

    save_image(
        args.output / "combined.jpg",
        result["combined_image"]
    )

    # --------------------------------------------------------
    # 8. Save four-panel comparison
    # --------------------------------------------------------

    comparison = create_comparison(
        result["original"],
        result["points_image"],
        result["boxes_image"],
        result["combined_image"]
    )

    save_image(
        args.output / "comparison.jpg",
        comparison
    )

    print("\nObject projection: COMPLETE")


if __name__ == "__main__":

    main()
