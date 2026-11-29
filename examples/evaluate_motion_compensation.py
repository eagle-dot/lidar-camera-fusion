import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from datasets.nuscenes_dataset import NuScenesDataset
from datasets.nuscenes_camera_dataset import (
    NuScenesCameraDataset
)

from fusion.transformations import (
    lidar_to_camera_transform
)

from fusion.projection import LidarCameraProjector


def find_nearest(timestamps, timestamp):

    index = np.searchsorted(timestamps, timestamp)

    if index == 0:
        return 0

    if index == len(timestamps):
        return len(timestamps) - 1

    before = timestamps[index - 1]
    after = timestamps[index]

    if timestamp - before <= after - timestamp:
        return index - 1

    return index


def calculate_ego_motion(lidar, camera):

    relative = (
        np.linalg.inv(camera.T_world_ego)
        @ lidar.T_world_ego
    )

    translation = relative[:3, 3]
    rotation = relative[:3, :3]

    translation_m = np.linalg.norm(translation)

    cos_theta = (
        np.trace(rotation) - 1.0
    ) / 2.0

    cos_theta = np.clip(
        cos_theta, -1.0, 1.0
    )

    rotation_deg = np.degrees(
        np.arccos(cos_theta)
    )

    return translation_m, rotation_deg


def compare_projections(static, compensated):

    common, idx_static, idx_comp = np.intersect1d(
        static.indices,
        compensated.indices,
        assume_unique=True,
        return_indices=True
    )

    delta = (
        compensated.pixels[idx_comp]
        - static.pixels[idx_static]
    )

    displacement = np.linalg.norm(
        delta,
        axis=1
    )

    depth = compensated.depth[idx_comp]

    return {
        "common": len(common),

        "static_only": (
            len(static) - len(common)
        ),

        "compensated_only": (
            len(compensated) - len(common)
        ),

        "delta": delta,
        "displacement": displacement,
        "depth": depth
    }


def statistics(values):

    values = np.asarray(values)

    if len(values) == 0:
        return {
            "mean": np.nan,
            "p50": np.nan,
            "p95": np.nan,
            "p99": np.nan,
            "max": np.nan
        }

    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values))
    }


def print_statistics(name, values, unit):

    stats = statistics(values)

    print(f"\n{name}")

    for key, value in stats.items():

        print(
            f"  {key:5s}: "
            f"{value:10.4f} {unit}"
        )


def evaluate_frame(lidar, camera, max_distance):

    height, width = camera.image.shape[:2]

    projector = LidarCameraProjector(
        intrinsic=camera.intrinsic,
        image_width=width,
        image_height=height,
        max_distance=max_distance
    )

    transform_static = lidar_to_camera_transform(
        lidar.T_ego_lidar,
        lidar.T_world_ego,
        camera.T_ego_camera,
        camera.T_world_ego,
        compensate_motion=False
    )

    transform_compensated = (
        lidar_to_camera_transform(
            lidar.T_ego_lidar,
            lidar.T_world_ego,
            camera.T_ego_camera,
            camera.T_world_ego,
            compensate_motion=True
        )
    )

    static = projector.project(
        lidar.points,
        transform_static
    )

    compensated = projector.project(
        lidar.points,
        transform_compensated
    )

    translation_m, rotation_deg = (
        calculate_ego_motion(lidar, camera)
    )

    comparison = compare_projections(
        static,
        compensated
    )

    comparison.update({
        "translation_m": translation_m,
        "rotation_deg": rotation_deg,
        "static_visible": len(static),
        "compensated_visible": len(compensated)
    })

    return comparison


def print_depth_statistics(depth, displacement):

    print("\n=== Displacement by camera depth ===")

    bins = [
        (0, 5),
        (5, 10),
        (10, 20),
        (20, 30),
        (30, 40),
        (40, 60),
        (60, np.inf)
    ]

    print(
        f"{'Depth (m)':>12s}"
        f"{'Points':>12s}"
        f"{'Mean (px)':>12s}"
        f"{'P95 (px)':>12s}"
        f"{'Max (px)':>12s}"
    )

    for lower, upper in bins:

        mask = (
            (depth >= lower)
            & (depth < upper)
        )

        values = displacement[mask]

        if len(values) == 0:
            continue

        stats = statistics(values)

        label = f"{lower}-{upper}"

        print(
            f"{label:>12s}"
            f"{len(values):12d}"
            f"{stats['mean']:12.3f}"
            f"{stats['p95']:12.3f}"
            f"{stats['max']:12.3f}"
        )


def write_csv(filename, records):

    if not records:
        return

    with open(filename, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Quantitative evaluation of "
            "LiDAR-camera ego-motion compensation"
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
        "--limit",
        type=int,
        default=0
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/motion_evaluation")
    )

    return parser.parse_args()


def main():

    args = parse_args()

    if args.limit < 0:
        raise ValueError("Invalid frame limit")

    if args.max_offset_ms < 0:
        raise ValueError("Invalid timestamp gate")

    cv2.setNumThreads(4)

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    lidar_dataset = NuScenesDataset(
        args.dataset,
        scene_index=args.scene
    )

    camera_dataset = NuScenesCameraDataset(
        args.dataset,
        scene_index=args.scene,
        channel=args.camera
    )

    lidar_timestamps = np.array([
        int(record["timestamp"])
        for record in lidar_dataset.records
    ], dtype=np.int64)

    if len(lidar_timestamps) == 0:
        raise RuntimeError("No LiDAR frames")

    if np.any(np.diff(lidar_timestamps) <= 0):
        raise RuntimeError("Invalid LiDAR timestamps")

    count = len(camera_dataset)

    if args.limit > 0:
        count = min(count, args.limit)

    print("Scene:", lidar_dataset.scene["name"])
    print("Camera:", args.camera)
    print("LiDAR frames:", len(lidar_dataset))
    print("Camera frames:", len(camera_dataset))
    print("Frames requested:", count)
    print()

    records = []

    all_displacements = []
    all_depths = []

    skipped = 0

    start = time.perf_counter()

    for camera_index in range(count):

        camera = camera_dataset[camera_index]

        lidar_index = find_nearest(
            lidar_timestamps,
            camera.timestamp_us
        )

        offset_ms = (
            lidar_timestamps[lidar_index]
            - camera.timestamp_us
        ) / 1000.0

        if abs(offset_ms) > args.max_offset_ms:

            skipped += 1
            continue

        lidar = lidar_dataset[lidar_index]

        result = evaluate_frame(
            lidar,
            camera,
            args.max_distance
        )

        displacement = result["displacement"]

        stats = statistics(displacement)

        all_displacements.append(displacement)
        all_depths.append(result["depth"])

        record = {
            "camera_index": camera_index,
            "lidar_index": lidar_index,

            "camera_timestamp_us":
                camera.timestamp_us,

            "lidar_timestamp_us":
                int(lidar_timestamps[lidar_index]),

            "lidar_minus_camera_ms":
                offset_ms,

            "ego_translation_m":
                result["translation_m"],

            "ego_rotation_deg":
                result["rotation_deg"],

            "static_visible":
                result["static_visible"],

            "compensated_visible":
                result["compensated_visible"],

            "common_points":
                result["common"],

            "static_only":
                result["static_only"],

            "compensated_only":
                result["compensated_only"],

            "mean_displacement_px":
                stats["mean"],

            "p50_displacement_px":
                stats["p50"],

            "p95_displacement_px":
                stats["p95"],

            "p99_displacement_px":
                stats["p99"],

            "max_displacement_px":
                stats["max"]
        }

        records.append(record)

        print(
            f"C{camera_index:04d} "
            f"L{lidar_index:04d} | "
            f"dt {offset_ms:+7.2f} ms | "
            f"move {result['translation_m']:6.3f} m | "
            f"rot {result['rotation_deg']:6.3f} deg | "
            f"common {result['common']:4d} | "
            f"mean {stats['mean']:6.2f} px | "
            f"P95 {stats['p95']:6.2f} px"
        )

    elapsed = time.perf_counter() - start

    if not records:
        raise RuntimeError("No valid frame pairs")

    displacement = np.concatenate(
        all_displacements
    )

    depth = np.concatenate(all_depths)

    translations = np.array([
        r["ego_translation_m"]
        for r in records
    ])

    rotations = np.array([
        r["ego_rotation_deg"]
        for r in records
    ])

    print("\n=== Motion compensation summary ===")

    print("Processed:", len(records))
    print("Skipped:", skipped)
    print(f"Wall time: {elapsed:.3f} s")

    print(
        "Total common point observations:",
        len(displacement)
    )

    print_statistics(
        "Ego translation",
        translations,
        "m"
    )

    print_statistics(
        "Ego rotation",
        rotations,
        "deg"
    )

    print_statistics(
        "Pixel displacement",
        displacement,
        "px"
    )

    print("\n=== Visibility statistics ===")

    for key in [
        "static_visible",
        "compensated_visible",
        "common_points",
        "static_only",
        "compensated_only"
    ]:

        values = [r[key] for r in records]

        print(
            f"{key:20s}: "
            f"mean={np.mean(values):.2f}, "
            f"total={np.sum(values)}"
        )

    if len(displacement) > 0:

        print("\n=== Displacement thresholds ===")

        for threshold in [1, 2, 5, 10, 20]:

            percentage = 100.0 * np.mean(
                displacement > threshold
            )

            print(
                f"> {threshold:2d} pixels: "
                f"{percentage:7.3f}%"
            )

        print_depth_statistics(
            depth,
            displacement
        )

    worst = max(
        records,
        key=lambda r: (
            r["p95_displacement_px"]
            if np.isfinite(
                r["p95_displacement_px"]
            )
            else -np.inf
        )
    )

    print("\n=== Worst frame by P95 ===")

    for key, value in worst.items():
        print(f"{key}: {value}")

    write_csv(
        args.output / "motion_evaluation.csv",
        records
    )

    np.savez_compressed(
        args.output / "point_displacements.npz",
        displacement_px=displacement,
        depth_m=depth
    )

    print("\nOutput directory:", args.output)
    print("Motion compensation evaluation: COMPLETE")


if __name__ == "__main__":
    main()
