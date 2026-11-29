import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from datasets.nuscenes_dataset import NuScenesDataset
from datasets.nuscenes_camera_dataset import NuScenesCameraDataset

from fusion.transformations import lidar_to_camera_transform
from fusion.projection import LidarCameraProjector
from visualization.camera_overlay import CameraOverlay


def find_nearest(timestamps, timestamp):

    index = int(np.searchsorted(timestamps, timestamp))

    if index == 0:
        return 0

    if index >= len(timestamps):
        return len(timestamps) - 1

    previous = index - 1

    if timestamp - timestamps[previous] <= timestamps[index] - timestamp:
        return previous

    return index


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="LiDAR-to-camera point cloud projection"
    )

    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument("--camera", default="CAM_FRONT")

    parser.add_argument(
        "--color",
        choices=["depth", "distance", "intensity"],
        default="depth"
    )

    parser.add_argument("--max-distance", type=float, default=60.0)
    parser.add_argument("--max-offset-ms", type=float, default=50.0)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--output", type=Path, default=Path("output"))

    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-motion-compensation", action="store_true")

    return parser.parse_args()


def main():

    args = parse_arguments()

    if args.limit < 0 or args.max_offset_ms < 0 or args.fps <= 0:
        raise ValueError("Invalid application arguments")

    cv2.setNumThreads(4)

    args.output.mkdir(parents=True, exist_ok=True)

    lidar_dataset = NuScenesDataset(
        args.dataset,
        args.scene
    )

    camera_dataset = NuScenesCameraDataset(
        args.dataset,
        scene_index=args.scene,
        channel=args.camera
    )

    lidar_timestamps = np.array(
        [int(r["timestamp"]) for r in lidar_dataset.records],
        dtype=np.int64
    )

    if np.any(np.diff(lidar_timestamps) <= 0):
        raise ValueError("Invalid LiDAR timestamp order")

    scene_name = lidar_dataset.scene["name"]

    count = len(camera_dataset)

    if args.limit > 0:
        count = min(count, args.limit)

    overlay = CameraOverlay(
        color_mode=args.color,
        max_distance=args.max_distance,
        radius=args.radius
    )

    compensate = not args.no_motion_compensation

    print("Scene:", scene_name)
    print("LiDAR frames:", len(lidar_dataset))
    print("Camera frames:", len(camera_dataset))
    print("Frames requested:", count)
    print("Camera:", args.camera)
    print("Color mode:", args.color)
    print("Motion compensation:", compensate)
    print()

    video = None
    video_size = None

    processed = 0
    skipped = 0

    projection_times = []
    rendering_times = []
    visible_counts = []

    start_time = time.perf_counter()

    try:

        with (args.output / "projection.csv").open(
            "w", newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "camera_index",
                "lidar_index",
                "camera_timestamp_us",
                "lidar_timestamp_us",
                "lidar_minus_camera_ms",
                "total_points",
                "visible_points",
                "projection_ms",
                "rendering_ms",
                "valid"
            ])

            for i in range(count):

                camera = camera_dataset[i]

                timestamp = int(camera.timestamp_us)

                lidar_index = find_nearest(
                    lidar_timestamps,
                    timestamp
                )

                lidar_timestamp = int(
                    lidar_timestamps[lidar_index]
                )

                offset_ms = (
                    lidar_timestamp - timestamp
                ) / 1000.0

                if abs(offset_ms) > args.max_offset_ms:

                    skipped += 1

                    writer.writerow([
                        i, lidar_index,
                        timestamp, lidar_timestamp,
                        offset_ms,
                        "", "", "", "", 0
                    ])

                    print(
                        f"Frame {i:04d}: skipped, "
                        f"offset={offset_ms:+.2f} ms"
                    )

                    continue

                lidar = lidar_dataset[lidar_index]

                image = camera.image

                height, width = image.shape[:2]

                # Coordinate transformation and projection.

                t0 = time.perf_counter()

                T_camera_lidar = lidar_to_camera_transform(
                    lidar.T_ego_lidar,
                    lidar.T_world_ego,
                    camera.T_ego_camera,
                    camera.T_world_ego,
                    compensate_motion=compensate
                )

                projector = LidarCameraProjector(
                    intrinsic=camera.intrinsic,
                    image_width=width,
                    image_height=height,
                    max_distance=args.max_distance
                )

                result = projector.project(
                    lidar.points,
                    T_camera_lidar
                )

                t1 = time.perf_counter()

                # Draw projected LiDAR points.

                fused = overlay.draw(image, result)

                overlay.draw_information(
                    fused,
                    [
                        f"{scene_name} | {args.camera}",
                        f"Camera {i} | LiDAR {lidar_index}",
                        f"LiDAR - camera: {offset_ms:+.2f} ms",
                        f"Points: {len(result)} / {len(lidar.points)}",
                        f"Ego compensation: {compensate}"
                    ]
                )

                t2 = time.perf_counter()

                projection_ms = (t1 - t0) * 1000.0
                rendering_ms = (t2 - t1) * 1000.0

                projection_times.append(projection_ms)
                rendering_times.append(rendering_ms)
                visible_counts.append(len(result))

                # Save the first valid frame.

                if processed == 0:

                    if not cv2.imwrite(
                        str(args.output / "original.jpg"),
                        image
                    ):
                        raise IOError("Cannot save original image")

                    if not cv2.imwrite(
                        str(args.output / "first_projection.jpg"),
                        fused
                    ):
                        raise IOError("Cannot save fused image")

                # Optional video recording.

                if not args.no_video:

                    if video is None:

                        video_size = (width, height)

                        video = cv2.VideoWriter(
                            str(
                                args.output /
                                "lidar_camera_fusion.mp4"
                            ),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            args.fps,
                            video_size
                        )

                        if not video.isOpened():
                            raise RuntimeError(
                                "Cannot open video writer"
                            )

                    if (width, height) != video_size:
                        raise ValueError("Image dimensions changed")

                    video.write(fused)

                # Record performance statistics.

                writer.writerow([
                    i,
                    lidar_index,
                    timestamp,
                    lidar_timestamp,
                    offset_ms,
                    len(lidar.points),
                    len(result),
                    projection_ms,
                    rendering_ms,
                    1
                ])

                processed += 1

                print(
                    f"Camera {i:04d} | "
                    f"LiDAR {lidar_index:04d} | "
                    f"offset {offset_ms:+7.2f} ms | "
                    f"points {len(result):5d} | "
                    f"projection {projection_ms:6.2f} ms | "
                    f"render {rendering_ms:6.2f} ms",
                    flush=True
                )

    finally:

        if video is not None:
            video.release()

    elapsed = time.perf_counter() - start_time

    print()
    print("=== Projection summary ===")
    print("Processed:", processed)
    print("Skipped:", skipped)
    print(f"Wall time: {elapsed:.3f} s")

    if processed == 0:
        raise RuntimeError("No valid synchronized frames")

    print(
        f"Mean visible points: "
        f"{np.mean(visible_counts):.1f}"
    )

    print(
        f"Mean projection: "
        f"{np.mean(projection_times):.3f} ms"
    )

    print(
        f"P95 projection: "
        f"{np.percentile(projection_times, 95):.3f} ms"
    )

    print(
        f"Mean rendering: "
        f"{np.mean(rendering_times):.3f} ms"
    )

    print(
        f"Overall throughput: "
        f"{processed / elapsed:.2f} FPS"
    )

    print("Output directory:", args.output)
    print("LiDAR-camera projection: COMPLETE")


if __name__ == "__main__":
    main()
