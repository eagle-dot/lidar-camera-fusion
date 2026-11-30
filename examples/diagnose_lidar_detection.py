from perception.cluster_merger import merge_clusters
import json
import time
from perception.partial_vehicle import PartialVehicleProfile, is_residual_ground
import argparse
from dataclasses import asdict
from perception.ground_geometry import GroundGeometry, analyze_ground_geometry
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from datasets.nuscenes_dataset import NuScenesDataset

from datasets.nuscenes_camera_dataset import (
    NuScenesCameraDataset
)

from perception.bounding_box import BoundingBox3D

from perception.lidar_detector import (
    DetectorConfig,
    LidarObjectDetector
)

from fusion.transformations import transform_points

from fusion.box_projection import (
    BoundingBoxProjector
)

from examples.demo_object_projection import (
    find_nearest
)


def analyze_clusters(
    detection,
    detector,
    projector,
    T_camera_ego
):

    records = []

    for label in np.unique(detection.cluster_labels):

        if label < 0:
            continue

        points = detection.object_points[
            detection.cluster_labels == label
        ]

        record = {

            "cluster_id": int(label),

            "num_points": len(points),

            "points": points,
            "ground_geometry": asdict(analyze_ground_geometry(points, detection.ground_plane)) if detection.ground_valid else {},

            "box": None,

            "projection": None,

            "accepted": False,

            "profiles": [],
            "reasons": []
        }

        if len(points) < detector.config.min_cluster_points:

            record["reasons"].append(
                "too_few_points"
            )

        try:

            box = BoundingBox3D.from_points(points)

        except ValueError:

            record["reasons"].append(
                "degenerate_box"
            )

            records.append(record)

            continue

        record["box"] = box
        record["profiles"] = detector.matching_profiles(box)
        record["accepted"] = (
            len(points) >= detector.config.min_cluster_points
            and detector.is_vehicle_candidate(box)
        )
        if record["accepted"]:
            record["reasons"] = []
        else:
            for profile in detector.get_vehicle_profiles():
                record["reasons"].extend(
                    f"{profile.name}:{reason}"
                    for reason in profile.rejection_reasons(box)
                )

        record["projection"] = projector.project_box(
            box,
            T_camera_ego
        )

        records.append(record)

    profile = PartialVehicleProfile()
    for record in records:
        g = record["ground_geometry"]
        record["residual_ground"] = is_residual_ground(g)
        reasons = profile.rejection_reasons(record["box"], g)
        record["partial_reasons"] = reasons
        record["partial_candidate"] = (not record["accepted"] and
            not record["residual_ground"] and not reasons)
    return records


def print_summary(records):

    reasons = Counter()

    accepted = 0
    visible = 0
    visible_accepted = 0

    for record in records:

        reasons.update(record["reasons"])

        accepted += int(record["accepted"])

        projection = record["projection"]

        if projection is not None and projection.valid:

            visible += 1

            if record["accepted"]:

                visible_accepted += 1

    print("\n=== Cluster summary ===")

    print("Total clusters:", len(records))

    print("Partial candidates:", sum(r["partial_candidate"] for r in records))
    print("Visible partial candidates:", sum(r["partial_candidate"] and r["projection"] is not None and r["projection"].valid for r in records))
    print("Accepted:", accepted)

    print("Rejected:", len(records) - accepted)

    print("Visible clusters:", visible)

    print("Visible accepted:", visible_accepted)

    print("\n=== Rejection reasons ===")

    for name, count in reasons.most_common():

        print(f"{name:22s}: {count}")

    print("\n=== Visible clusters ===")

    print(
        f"{'ID':>4} {'N':>5} "
        f"{'X':>7} {'Y':>7} {'Z':>7} "
        f"{'L':>6} {'W':>6} {'H':>6} "
        f"Status"
    )

    for record in records:

        box = record["box"]

        projection = record["projection"]

        if box is None or not projection.valid:

            continue

        status = (
            "ACCEPTED:" + ",".join(record["profiles"])
            if record["accepted"]
            else ("PARTIAL" if record["partial_candidate"] else ",".join(record["reasons"]))
        )

        x, y, z = box.center

        print(

            f"{record['cluster_id']:4d} "

            f"{record['num_points']:5d} "

            f"{x:7.2f} {y:7.2f} {z:7.2f} "

            f"{box.length:6.2f} "

            f"{box.width:6.2f} "

            f"{box.height:6.2f} "

            f"{status}"
        )


def write_csv(path, records):

    fields = [

        "cluster_id",
        "num_points",

        "center_x",
        "center_y",
        "center_z",

        "length",
        "width",
        "height",

        "yaw_deg",

        "accepted",
        "visible",
        "reasons",
        "profiles",

        "xmin",
        "ymin",
        "xmax",
        "ymax"
    ]

    fields.extend(GroundGeometry.__dataclass_fields__)
    fields.extend(["partial_candidate", "partial_reasons", "residual_ground"])

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for record in records:

            box = record["box"]

            projection = record["projection"]

            row = {

                "cluster_id": record["cluster_id"],

                "num_points": record["num_points"],

                "accepted": record["accepted"],

                "visible": (
                    projection is not None
                    and projection.valid
                ),

                "reasons": ",".join(record["reasons"]),
                "profiles": ",".join(record["profiles"])
            }

            if box is not None:

                row.update({

                    "center_x": box.center[0],

                    "center_y": box.center[1],

                    "center_z": box.center[2],

                    "length": box.length,

                    "width": box.width,

                    "height": box.height,

                    "yaw_deg": np.rad2deg(box.yaw)
                })

            if row["visible"]:

                row.update(dict(zip(

                    ["xmin", "ymin", "xmax", "ymax"],

                    projection.bbox_xyxy
                )))

            row.update(record["ground_geometry"])
            row.update(partial_candidate=record["partial_candidate"], partial_reasons=",".join(record["partial_reasons"]), residual_ground=record["residual_ground"])
            writer.writerow(row)


def draw_camera(image, records):

    output = image.copy()

    # Draw rejected boxes first.

    ordered = sorted(
        records,
        key=lambda r: 2 if r["accepted"] else int(r["partial_candidate"])
    )

    for record in ordered:

        projection = record["projection"]

        if projection is None or not projection.valid:

            continue

        color = (
            (0, 255, 0)
            if record["accepted"]
            else ((0, 165, 255) if record["partial_candidate"] else (0, 0, 255))
        )

        for segment in projection.segments_image:

            a = tuple(segment[0].astype(int))

            b = tuple(segment[1].astype(int))

            cv2.line(
                output,
                a,
                b,
                color,
                1,
                cv2.LINE_AA
            )

        x1, y1, x2, y2 = np.rint(
            projection.bbox_xyxy
        ).astype(int)

        text = (
            f"C{record['cluster_id']} "
            f"N={record['num_points']}"
        )

        position = (
            x1,
            max(15, y1 - 5)
        )

        cv2.putText(
            output,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3
        )

        cv2.putText(
            output,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

    return output


def draw_bev(detection, records):

    width = 700
    height = 1300

    scale = 20.0

    origin_x = width // 2
    origin_y = height - 50

    image = np.full(
        (height, width, 3),
        30,
        dtype=np.uint8
    )

    def to_pixels(points):

        points = np.asarray(points)

        return np.rint(np.column_stack((

            origin_x - points[:, 1] * scale,

            origin_y - points[:, 0] * scale

        ))).astype(np.int32)

    # Distance grid.

    for distance in range(0, 61, 5):

        v = int(origin_y - distance * scale)

        cv2.line(
            image,
            (50, v),
            (width - 50, v),
            (65, 65, 65),
            1
        )

        cv2.putText(
            image,
            f"{distance}m",
            (5, v),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (180, 180, 180),
            1
        )

    # All non-ground points.

    pixels = to_pixels(
        detection.object_points
    )

    for u, v in pixels:

        if 0 <= u < width and 0 <= v < height:

            cv2.circle(
                image,
                (u, v),
                1,
                (120, 120, 120),
                -1
            )

    # Cluster bounding boxes.

    for record in records:

        box = record["box"]

        if box is None:

            continue

        color = (
            (0, 255, 0)
            if record["accepted"]
            else ((0, 165, 255) if record["partial_candidate"] else (0, 0, 255))
        )

        footprint = box.corners()[:4]

        polygon = to_pixels(footprint)

        cv2.polylines(
            image,
            [polygon],
            True,
            color,
            1,
            cv2.LINE_AA
        )

        center = to_pixels(
            box.center.reshape(1, 3)
        )[0]

        cv2.putText(
            image,
            f"C{record['cluster_id']}",
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

    # Ego position.

    cv2.circle(
        image,
        (origin_x, origin_y),
        7,
        (255, 180, 0),
        -1
    )

    return image


def save_image(path, image):

    if not cv2.imwrite(str(path), image):

        raise RuntimeError(
            f"Failed to save {path}"
        )

    print("Saved:", path)


def main():

    parser = argparse.ArgumentParser()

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
        "--output",
        type=Path,
        default=Path("output/detection_diagnostics")
    )

    parser.add_argument("--vertical-weight", type=float, default=1.0)
    parser.add_argument("--adaptive-dbscan", action="store_true")
    parser.add_argument("--band-overlap", type=float, default=2.0)
    parser.add_argument("--min-shared-points", type=int, default=3)
    parser.add_argument("--enable-truck-profile", action="store_true")
    parser.add_argument("--enable-cluster-merging", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.vertical_weight <= 1:
        parser.error("--vertical-weight must be in [0, 1]")

    cv2.setNumThreads(4)

    o3d.utility.random.seed(42)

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

    if not 0 <= args.frame < len(camera_dataset):

        raise ValueError("Invalid camera frame")

    camera = camera_dataset[args.frame]

    timestamps = np.array([

        int(r["timestamp"])

        for r in lidar_dataset.records

    ], dtype=np.int64)

    lidar_index = find_nearest(
        timestamps,
        camera.timestamp_us
    )

    offset_ms = (
        timestamps[lidar_index]
        - camera.timestamp_us
    ) / 1000.0

    if abs(offset_ms) > 50:

        raise RuntimeError(
            "Timestamp offset exceeds 50 ms"
        )

    lidar = lidar_dataset[lidar_index]

    points_ego = transform_points(
        lidar.points[:, :3],
        lidar.T_ego_lidar
    )

    detector = LidarObjectDetector(DetectorConfig(
        enable_truck_profile=args.enable_truck_profile,
        dbscan_vertical_weight=args.vertical_weight,
        dbscan_adaptive=args.adaptive_dbscan,
        dbscan_band_overlap=args.band_overlap,
        dbscan_min_shared_points=args.min_shared_points
    ))

    detection = detector.detect(points_ego)

    if not detection.ground_valid:

        raise RuntimeError(
            "Ground plane invalid"
        )

    height, width = camera.image.shape[:2]

    projector = BoundingBoxProjector(
        camera.intrinsic,
        width,
        height
    )

    T_camera_ego = (
        projector.ego_to_camera_transform(

            camera.T_ego_camera,

            lidar.T_world_ego,

            camera.T_world_ego
        )
    )

    records = analyze_clusters(

        detection,

        detector,

        projector,

        T_camera_ego
    )

    print("Scene:", lidar_dataset.scene["name"])

    print("Camera frame:", args.frame)

    print("LiDAR frame:", lidar_index)

    print("Offset:", offset_ms, "ms")

    print("Vertical weight:", args.vertical_weight)
    print("Adaptive DBSCAN:", args.adaptive_dbscan)
    print("Band overlap:", args.band_overlap)
    print("Min shared points:", args.min_shared_points)
    print("Profiles:", [p.name for p in detector.get_vehicle_profiles()])
    print("Counts:", detection.counts)
    print("Timings (ms):", detection.timings)
    print_summary(records)

    assert len(records) == detection.counts["clusters"]

    assert sum(
        r["accepted"] for r in records
    ) == len(detection.boxes)

    np.savez_compressed(args.output / "cluster_points.npz",
                        points=detection.object_points,
                        labels=detection.cluster_labels,
                        ground_plane=detection.ground_plane)

    write_csv(
        args.output / "clusters.csv",
        records
    )

    camera_image = draw_camera(
        camera.image,
        records
    )

    bev_image = draw_bev(
        detection,
        records
    )

    save_image(
        args.output / "camera_clusters.jpg",
        camera_image
    )

    save_image(
        args.output / "bev_clusters.jpg",
        bev_image
    )

    if args.enable_cluster_merging:
        start = time.perf_counter()
        merged, audit = merge_clusters(records, detector.get_vehicle_profiles())
        for r in merged:
            if "merged_from" in r:
                r["ground_geometry"] = asdict(analyze_ground_geometry(r["points"], detection.ground_plane))
                r["residual_ground"] = is_residual_ground(r["ground_geometry"])
                r["partial_reasons"] = PartialVehicleProfile().rejection_reasons(r["box"], r["ground_geometry"])
                r["projection"] = projector.project_box(r["box"], T_camera_ego)
        print("Merge analysis ms:", (time.perf_counter()-start)*1000)
        print("Merged pairs:", [r for r in audit if r["reason"] == "merged"])
        assert sum(r["num_points"] for r in merged) == sum(r["num_points"] for r in records)
        assert sum(r["accepted"] for r in merged) == sum(r["accepted"] for r in records)
        assert sum(r["partial_candidate"] for r in merged) == sum(r["partial_candidate"] for r in records)
        (args.output / "merge_audit.json").write_text(json.dumps(audit, indent=2))
        write_csv(args.output / "merged_clusters.csv", merged)
        save_image(args.output / "camera_merged.jpg", draw_camera(camera.image, merged))
        save_image(args.output / "bev_merged.jpg", draw_bev(detection, merged))
    print("\nCluster diagnostics: COMPLETE")


if __name__ == "__main__":

    main()
