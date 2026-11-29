import argparse
from pathlib import Path

import cv2
import numpy as np

from datasets.nuscenes_dataset import NuScenesDataset
from datasets.nuscenes_camera_dataset import (
    NuScenesCameraDataset
)

from fusion.projection import LidarCameraProjector

from visualization.camera_overlay import CameraOverlay

from examples.evaluate_motion_compensation import (
    find_nearest,
    statistics
)


MODES = (
    "static",
    "translation",
    "rotation",
    "full"
)


def create_transformations(lidar, camera):

    A = lidar.T_ego_lidar
    B_inv = np.linalg.inv(camera.T_ego_camera)

    D = (
        np.linalg.inv(camera.T_world_ego)
        @ lidar.T_world_ego
    )

    D_translation = np.eye(4)
    D_translation[:3, 3] = D[:3, 3]

    D_rotation = np.eye(4)
    D_rotation[:3, :3] = D[:3, :3]

    return {
        "static": B_inv @ A,

        "translation":
            B_inv @ D_translation @ A,

        "rotation":
            B_inv @ D_rotation @ A,

        "full":
            B_inv @ D @ A
    }


def project_all_modes(lidar, camera, max_distance):

    height, width = camera.image.shape[:2]

    projector = LidarCameraProjector(
        intrinsic=camera.intrinsic,
        image_width=width,
        image_height=height,
        max_distance=max_distance
    )

    transforms = create_transformations(
        lidar,
        camera
    )

    return {
        mode: projector.project(
            lidar.points,
            transform
        )
        for mode, transform in transforms.items()
    }


def match_all_modes(projections):

    common = projections["static"].indices

    for mode in MODES[1:]:

        common = np.intersect1d(
            common,
            projections[mode].indices,
            assume_unique=True
        )

    matched = {}

    for mode in MODES:

        result = projections[mode]

        positions = np.searchsorted(
            result.indices,
            common
        )

        matched[mode] = result.pixels[positions]

    return common, matched


def draw_text(image, lines):

    for i, line in enumerate(lines):

        position = (20, 35 + i * 30)

        cv2.putText(
            image,
            line,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 0),
            4,
            cv2.LINE_AA
        )

        cv2.putText(
            image,
            line,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return image


def draw_colorbar(image, max_color_px):

    height, width = image.shape[:2]

    bar_width = 240
    bar_height = 16

    x = width - bar_width - 30
    y = height - 65

    gradient = np.linspace(
        0, 255, bar_width
    ).astype(np.uint8)

    gradient = np.tile(
        gradient,
        (bar_height, 1)
    )

    colorbar = cv2.applyColorMap(
        gradient,
        cv2.COLORMAP_TURBO
    )

    image[
        y:y + bar_height,
        x:x + bar_width
    ] = colorbar

    for fraction in [0.0, 0.5, 1.0]:

        label = (
            f"{fraction * max_color_px:.0f}px"
        )

        px = x + int(
            fraction * (bar_width - 30)
        )

        cv2.putText(
            image,
            label,
            (px, y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )


def draw_vectors(
    image,
    static_pixels,
    corrected_pixels,
    title,
    max_vectors=400,
    arrow_scale=3.0,
    max_color_px=20.0
):

    output = (
        image.astype(np.float32) * 0.65
    ).astype(np.uint8)

    delta = corrected_pixels - static_pixels

    displacement = np.linalg.norm(
        delta,
        axis=1
    )

    stats = statistics(displacement)

    if len(displacement) == 0:

        return draw_text(
            output,
            [title, "No common points"]
        )

    # Deterministic sampling.
    # Use the same points for all modes.

    count = min(
        max_vectors,
        len(displacement)
    )

    selected = np.linspace(
        0,
        len(displacement) - 1,
        count,
        dtype=np.int64
    )

    normalized = np.clip(
        displacement[selected] / max_color_px,
        0.0,
        1.0
    )

    colors = cv2.applyColorMap(
        (normalized * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO
    ).reshape(-1, 3)

    for j, index in enumerate(selected):

        start = static_pixels[index]

        end = (
            start
            + arrow_scale * delta[index]
        )

        p0 = tuple(
            np.rint(start).astype(int)
        )

        p1 = tuple(
            np.rint(end).astype(int)
        )

        color = tuple(
            int(c) for c in colors[j]
        )

        cv2.circle(
            output,
            p0,
            2,
            color,
            -1,
            cv2.LINE_AA
        )

        cv2.arrowedLine(
            output,
            p0,
            p1,
            color,
            1,
            cv2.LINE_AA,
            tipLength=0.25
        )

    draw_colorbar(
        output,
        max_color_px
    )

    draw_text(
        output,
        [
            title,

            f"Common points: "
            f"{len(displacement)}",

            f"Mean: {stats['mean']:.2f}px | "
            f"P95: {stats['p95']:.2f}px",

            f"Max: {stats['max']:.2f}px | "
            f"Arrow scale: {arrow_scale:.1f}x"
        ]
    )

    return output


def create_comparison(
    lidar,
    camera,
    overlay,
    args
):

    projections = project_all_modes(
        lidar,
        camera,
        args.max_distance
    )

    common, matched = match_all_modes(
        projections
    )

    image = camera.image

    static_image = overlay.draw(
        image,
        projections["static"]
    )

    full_image = overlay.draw(
        image,
        projections["full"]
    )

    draw_text(
        static_image,
        [
            "Without compensation",
            f"Visible: {len(projections['static'])}"
        ]
    )

    draw_text(
        full_image,
        [
            "Full compensation",
            f"Visible: {len(projections['full'])}"
        ]
    )

    original = draw_text(
        image.copy(),
        [
            "Original camera image",
            f"Camera frame: {camera.index}"
        ]
    )

    panels = {}

    print(
        f"\nCamera {camera.index} | "
        f"Common across all modes: {len(common)}"
    )

    for mode in MODES[1:]:

        panels[mode] = draw_vectors(
            image,
            matched["static"],
            matched[mode],
            title=mode.upper() + " displacement",
            max_vectors=args.max_vectors,
            arrow_scale=args.arrow_scale,
            max_color_px=args.max_color_px
        )

        displacement = np.linalg.norm(
            matched[mode] - matched["static"],
            axis=1
        )

        stats = statistics(displacement)

        print(
            f"{mode:12s} | "
            f"mean {stats['mean']:7.3f} px | "
            f"P95 {stats['p95']:7.3f} px | "
            f"max {stats['max']:7.3f} px"
        )

    images = [
        original,
        static_image,
        full_image,
        panels["translation"],
        panels["rotation"],
        panels["full"]
    ]

    # Resize each panel for the combined view.

    images = [
        cv2.resize(
            panel,
            (args.panel_width, args.panel_height),
            interpolation=cv2.INTER_AREA
        )
        for panel in images
    ]

    top = np.hstack(images[:3])
    bottom = np.hstack(images[3:])

    comparison = np.vstack(
        [top, bottom]
    )

    return comparison, panels


def parse_args():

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
        "--camera",
        default="CAM_FRONT"
    )

    parser.add_argument(
        "--frame",
        type=int,
        default=0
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
        "--max-vectors",
        type=int,
        default=400
    )

    parser.add_argument(
        "--arrow-scale",
        type=float,
        default=3.0
    )

    parser.add_argument(
        "--max-color-px",
        type=float,
        default=20.0
    )

    parser.add_argument(
        "--panel-width",
        type=int,
        default=960
    )

    parser.add_argument(
        "--panel-height",
        type=int,
        default=540
    )

    parser.add_argument(
        "--video",
        action="store_true"
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=12.0
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/motion_visualization")
    )

    return parser.parse_args()


def save_image(path, image):

    if not cv2.imwrite(str(path), image):

        raise RuntimeError(
            f"Cannot write {path}"
        )


def main():

    args = parse_args()

    if (
        args.max_vectors <= 0
        or args.arrow_scale <= 0
        or args.max_color_px <= 0
        or args.panel_width <= 0
        or args.panel_height <= 0
        or args.fps <= 0
        or args.max_offset_ms < 0
    ):

        raise ValueError("Invalid arguments")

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

    if (
        len(lidar_timestamps) == 0
        or np.any(np.diff(lidar_timestamps) <= 0)
    ):

        raise RuntimeError(
            "Invalid LiDAR timestamps"
        )

    if not 0 <= args.frame < len(camera_dataset):

        raise ValueError("Invalid camera frame")

    overlay = CameraOverlay(
        color_mode="depth",
        max_distance=args.max_distance,
        radius=2
    )

    if args.video:

        frame_indices = range(
            args.frame,
            len(camera_dataset)
        )

    else:

        frame_indices = [args.frame]

    writer = None

    processed = 0
    skipped = 0

    try:

        for camera_index in frame_indices:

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

            print(
                f"\nLiDAR {lidar_index} | "
                f"Offset {offset_ms:+.3f} ms"
            )

            comparison, panels = create_comparison(
                lidar,
                camera,
                overlay,
                args
            )

            if processed == 0 or not args.video:

                save_image(
                    args.output /
                    f"comparison_{camera_index:04d}.png",
                    comparison
                )

                for mode, panel in panels.items():

                    save_image(
                        args.output /
                        f"{mode}_{camera_index:04d}.png",
                        panel
                    )

            if args.video:

                if writer is None:

                    height, width = (
                        comparison.shape[:2]
                    )

                    writer = cv2.VideoWriter(
                        str(
                            args.output /
                            "motion_comparison.mp4"
                        ),
                        cv2.VideoWriter_fourcc(
                            *"mp4v"
                        ),
                        args.fps,
                        (width, height)
                    )

                    if not writer.isOpened():

                        raise RuntimeError(
                            "Cannot open video writer"
                        )

                writer.write(comparison)

            processed += 1

    finally:

        if writer is not None:

            writer.release()

    print("\nProcessed:", processed)
    print("Skipped:", skipped)

    if processed == 0:

        raise RuntimeError("No valid frame pairs")

    print("Output:", args.output)
    print("Motion visualization: COMPLETE")


if __name__ == "__main__":
    main()
