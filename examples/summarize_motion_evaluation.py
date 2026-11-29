import argparse
import csv
from pathlib import Path

import numpy as np


SCENE_NAMES = [
    "scene-0061",
    "scene-0103",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-0916",
    "scene-1077",
    "scene-1094",
    "scene-1100"
]


def statistics(values):

    values = np.asarray(values)

    if len(values) == 0:
        return {
            key: np.nan
            for key in [
                "mean", "p50", "p95",
                "p99", "max"
            ]
        }

    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values))
    }


def load_scene(root, scene_index):

    directory = root / f"scene_{scene_index}"

    csv_path = directory / "motion_evaluation.csv"
    npz_path = directory / "point_displacements.npz"

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    if not npz_path.is_file():
        raise FileNotFoundError(npz_path)

    with open(csv_path, newline="") as file:

        records = list(csv.DictReader(file))

    if not records:
        raise RuntimeError(f"Empty CSV: {csv_path}")

    with np.load(npz_path) as data:

        displacement = data["displacement_px"]
        depth = data["depth_m"]

    translation = np.array([
        float(r["ego_translation_m"])
        for r in records
    ])

    rotation = np.array([
        float(r["ego_rotation_deg"])
        for r in records
    ])

    offsets = np.array([
        float(r["lidar_minus_camera_ms"])
        for r in records
    ])

    counts = {}

    for key in [
        "static_visible",
        "compensated_visible",
        "common_points",
        "static_only",
        "compensated_only"
    ]:

        counts[key] = sum(
            int(r[key])
            for r in records
        )

    assert len(displacement) == len(depth)

    assert (
        len(displacement)
        == counts["common_points"]
    )

    assert (
        counts["static_visible"]
        == counts["common_points"]
        + counts["static_only"]
    )

    assert (
        counts["compensated_visible"]
        == counts["common_points"]
        + counts["compensated_only"]
    )

    return {
        "scene_index": scene_index,
        "scene_name": SCENE_NAMES[scene_index],
        "records": records,
        "frames": len(records),
        "translation": translation,
        "rotation": rotation,
        "offsets": offsets,
        "displacement": displacement,
        "depth": depth,
        "counts": counts
    }


def summarize_scene(scene):

    d = scene["displacement"]
    t = scene["translation"]
    r = scene["rotation"]

    ds = statistics(d)
    ts = statistics(t)
    rs = statistics(r)

    counts = scene["counts"]

    union = (
        counts["common_points"]
        + counts["static_only"]
        + counts["compensated_only"]
    )

    return {
        "scene_index": scene["scene_index"],
        "scene_name": scene["scene_name"],
        "frames": scene["frames"],
        "common_points": len(d),

        "mean_abs_offset_ms":
            float(np.mean(np.abs(scene["offsets"]))),

        "mean_translation_m": ts["mean"],
        "p95_translation_m": ts["p95"],
        "max_translation_m": ts["max"],

        "mean_rotation_deg": rs["mean"],
        "p95_rotation_deg": rs["p95"],
        "max_rotation_deg": rs["max"],

        "mean_displacement_px": ds["mean"],
        "p50_displacement_px": ds["p50"],
        "p95_displacement_px": ds["p95"],
        "p99_displacement_px": ds["p99"],
        "max_displacement_px": ds["max"],

        "above_1px_pct":
            float(100 * np.mean(d > 1)),

        "above_2px_pct":
            float(100 * np.mean(d > 2)),

        "above_5px_pct":
            float(100 * np.mean(d > 5)),

        "above_10px_pct":
            float(100 * np.mean(d > 10)),

        "above_20px_pct":
            float(100 * np.mean(d > 20)),

        "visibility_iou_pct":
            100.0 * counts["common_points"] / union
            if union else np.nan
    }


def print_scene_table(summaries):

    print("\n=== Per-scene comparison ===")

    print(
        f"{'Scene':>12s}"
        f"{'Frames':>8s}"
        f"{'Move(cm)':>11s}"
        f"{'Rot(deg)':>11s}"
        f"{'Mean(px)':>11s}"
        f"{'P95(px)':>11s}"
        f"{'Max(px)':>11s}"
        f"{'>5px(%)':>11s}"
    )

    for row in summaries:

        print(
            f"{row['scene_name']:>12s}"
            f"{row['frames']:8d}"
            f"{row['mean_translation_m']*100:11.3f}"
            f"{row['mean_rotation_deg']:11.4f}"
            f"{row['mean_displacement_px']:11.3f}"
            f"{row['p95_displacement_px']:11.3f}"
            f"{row['max_displacement_px']:11.3f}"
            f"{row['above_5px_pct']:11.3f}"
        )


def print_statistics(name, values, unit):

    print(f"\n{name}")

    for key, value in statistics(values).items():

        print(
            f"  {key:5s}: "
            f"{value:12.5f} {unit}"
        )


def print_depth_statistics(depth, displacement):

    bins = [
        (0, 5),
        (5, 10),
        (10, 20),
        (20, 30),
        (30, 40),
        (40, 60),
        (60, np.inf)
    ]

    print("\n=== Global depth statistics ===")

    print(
        f"{'Depth(m)':>12s}"
        f"{'Points':>12s}"
        f"{'Mean(px)':>12s}"
        f"{'P95(px)':>12s}"
        f"{'Max(px)':>12s}"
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


def print_global_statistics(scenes):

    displacement = np.concatenate([
        s["displacement"] for s in scenes
    ])

    depth = np.concatenate([
        s["depth"] for s in scenes
    ])

    translation = np.concatenate([
        s["translation"] for s in scenes
    ])

    rotation = np.concatenate([
        s["rotation"] for s in scenes
    ])

    offsets = np.concatenate([
        s["offsets"] for s in scenes
    ])

    frames = sum(
        s["frames"] for s in scenes
    )

    print("\n=== Global evaluation ===")

    print("Scenes:", len(scenes))
    print("Frames:", frames)

    print(
        "Common point observations:",
        len(displacement)
    )

    print_statistics(
        "Absolute timestamp offset",
        np.abs(offsets),
        "ms"
    )

    print_statistics(
        "Ego translation",
        translation,
        "m"
    )

    print_statistics(
        "Ego rotation",
        rotation,
        "deg"
    )

    print_statistics(
        "Pixel displacement",
        displacement,
        "px"
    )

    print("\n=== Global displacement thresholds ===")

    for threshold in [1, 2, 5, 10, 20]:

        count = np.count_nonzero(
            displacement > threshold
        )

        percentage = (
            100.0 * count / len(displacement)
        )

        print(
            f"> {threshold:2d} px: "
            f"{count:10d} points | "
            f"{percentage:8.3f}%"
        )

    counts = {}

    for key in [
        "static_visible",
        "compensated_visible",
        "common_points",
        "static_only",
        "compensated_only"
    ]:

        counts[key] = sum(
            s["counts"][key]
            for s in scenes
        )

    print("\n=== Global visibility ===")

    for key, value in counts.items():

        print(f"{key:22s}: {value}")

    union = (
        counts["common_points"]
        + counts["static_only"]
        + counts["compensated_only"]
    )

    iou = (
        100.0 * counts["common_points"] / union
    )

    print(f"Visibility IoU: {iou:.4f}%")

    print_depth_statistics(
        depth,
        displacement
    )


def print_rankings(summaries):

    print("\n=== Scenes ranked by mean displacement ===")

    ranked = sorted(
        summaries,
        key=lambda r: r["mean_displacement_px"],
        reverse=True
    )

    for i, row in enumerate(ranked, 1):

        print(
            f"{i:2d}. "
            f"{row['scene_name']} | "
            f"mean "
            f"{row['mean_displacement_px']:.3f} px | "
            f"P95 "
            f"{row['p95_displacement_px']:.3f} px"
        )


def print_worst_frame(scenes):

    candidates = []

    for scene in scenes:

        for row in scene["records"]:

            p95 = float(
                row["p95_displacement_px"]
            )

            if np.isfinite(p95):

                candidates.append(
                    (p95, scene["scene_name"], row)
                )

    if not candidates:
        return

    _, scene_name, row = max(
        candidates,
        key=lambda item: item[0]
    )

    print("\n=== Global worst frame by P95 ===")

    print("Scene:", scene_name)

    for key, value in row.items():

        print(f"{key:28s}: {value}")


def write_csv(path, records):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


def main():

    parser = argparse.ArgumentParser(
        description="Aggregate motion evaluations"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("output/motion_all_scenes")
    )

    args = parser.parse_args()

    scenes = []

    for scene_index in range(10):

        scene = load_scene(
            args.input,
            scene_index
        )

        scenes.append(scene)

        print(
            f"Loaded {scene['scene_name']} | "
            f"frames {scene['frames']} | "
            f"points {len(scene['displacement'])}"
        )

    summaries = [
        summarize_scene(scene)
        for scene in scenes
    ]

    print_scene_table(summaries)

    print_global_statistics(scenes)

    print_rankings(summaries)

    print_worst_frame(scenes)

    output = (
        args.input / "scene_summary.csv"
    )

    write_csv(output, summaries)

    print("\nOutput:", output)
    print("Multi-scene evaluation: COMPLETE")


if __name__ == "__main__":
    main()
