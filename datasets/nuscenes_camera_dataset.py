
from pathlib import Path
from dataclasses import dataclass

import json
import cv2
import numpy as np

from scipy.spatial.transform import Rotation


# ============================================================
# Coordinate transformation
# ============================================================

def make_transform(record):

    # nuScenes quaternion format:
    # [w, x, y, z]
    #
    # scipy quaternion format:
    # [x, y, z, w]

    w, x, y, z = record["rotation"]

    R = Rotation.from_quat(
        [x, y, z, w]
    ).as_matrix()

    t = np.asarray(
        record["translation"],
        dtype=np.float64
    )

    T = np.eye(4, dtype=np.float64)

    T[:3, :3] = R
    T[:3, 3] = t

    return T


# ============================================================
# Camera frame
# ============================================================

@dataclass
class CameraFrame:

    index: int

    timestamp: float

    timestamp_us: int

    sample_data_token: str

    image: np.ndarray

    intrinsic: np.ndarray

    T_ego_camera: np.ndarray

    T_world_ego: np.ndarray

    is_keyframe: bool

    filename: str

    @property
    def T_world_camera(self):

        return (
            self.T_world_ego @
            self.T_ego_camera
        )


# ============================================================
# nuScenes camera dataset
# ============================================================

class NuScenesCameraDataset:

    def __init__(
        self,
        root,
        scene_index=0,
        channel="CAM_FRONT",
        version="v1.0-mini"
    ):

        self.root = Path(root)

        self.metadata = (
            self.root / version
        )

        self.channel = channel

        self.scene_index = scene_index

        # Load metadata tables.

        self.scenes = self.load_table(
            "scene"
        )

        self.samples = self.load_index(
            "sample"
        )

        self.sample_data = self.load_index(
            "sample_data"
        )

        self.sensors = self.load_index(
            "sensor"
        )

        self.calibrated_sensors = (
            self.load_index(
                "calibrated_sensor"
            )
        )

        self.ego_poses = self.load_index(
            "ego_pose"
        )

        if not 0 <= scene_index < len(self.scenes):

            raise ValueError(
                f"Invalid scene index: {scene_index}"
            )

        self.scene = self.scenes[
            scene_index
        ]

        self.scene_name = self.scene[
            "name"
        ]

        self.sample_tokens = (
            self.collect_sample_tokens()
        )

        self.frames = (
            self.collect_camera_frames()
        )

        if not self.frames:

            raise RuntimeError(
                f"No frames found for {channel}"
            )

    # --------------------------------------------------------
    # Metadata loading
    # --------------------------------------------------------

    def load_table(self, name):

        path = (
            self.metadata /
            f"{name}.json"
        )

        with path.open("r") as f:

            return json.load(f)

    def load_index(self, name):

        records = self.load_table(
            name
        )

        return {
            record["token"]: record
            for record in records
        }

    # --------------------------------------------------------
    # Collect samples belonging to selected scene
    # --------------------------------------------------------

    def collect_sample_tokens(self):

        tokens = set()

        token = self.scene[
            "first_sample_token"
        ]

        while token:

            tokens.add(token)

            sample = self.samples[token]

            token = sample["next"]

        return tokens

    # --------------------------------------------------------
    # Collect keyframes and non-keyframes
    # --------------------------------------------------------

    def collect_camera_frames(self):

        frames = []

        for record in self.sample_data.values():

            if (
                record["sample_token"]
                not in self.sample_tokens
            ):

                continue

            calibration = (
                self.calibrated_sensors[
                    record[
                        "calibrated_sensor_token"
                    ]
                ]
            )

            sensor = self.sensors[
                calibration["sensor_token"]
            ]

            if sensor["channel"] != self.channel:

                continue

            frames.append(record)

        frames.sort(
            key=lambda r: r["timestamp"]
        )

        return frames

    # --------------------------------------------------------
    # Dataset interface
    # --------------------------------------------------------

    def __len__(self):

        return len(self.frames)

    def get_frame_info(self, index):

        return self.frames[index]

    def __getitem__(self, index):

        record = self.frames[index]

        path = (
            self.root /
            record["filename"]
        )

        image = cv2.imread(str(path))

        if image is None:

            raise RuntimeError(
                f"Cannot load image: {path}"
            )

        calibration = (
            self.calibrated_sensors[
                record[
                    "calibrated_sensor_token"
                ]
            ]
        )

        ego_pose = self.ego_poses[
            record["ego_pose_token"]
        ]

        intrinsic = np.asarray(
            calibration["camera_intrinsic"],
            dtype=np.float64
        )

        T_ego_camera = make_transform(
            calibration
        )

        T_world_ego = make_transform(
            ego_pose
        )

        timestamp_us = int(
            record["timestamp"]
        )

        return CameraFrame(

            index=index,

            timestamp=timestamp_us * 1e-6,

            timestamp_us=timestamp_us,

            sample_data_token=record["token"],

            image=image,

            intrinsic=intrinsic,

            T_ego_camera=T_ego_camera,

            T_world_ego=T_world_ego,

            is_keyframe=record["is_key_frame"],

            filename=record["filename"]
        )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    def print_summary(self):

        timestamps = np.asarray(
            [
                frame["timestamp"]
                for frame in self.frames
            ],
            dtype=np.int64
        )

        intervals = (
            np.diff(timestamps) * 1e-6
        )

        keyframes = sum(
            frame["is_key_frame"]
            for frame in self.frames
        )

        duration = (
            timestamps[-1] -
            timestamps[0]
        ) * 1e-6

        print("\n=== Camera dataset ===")

        print("Scene index:", self.scene_index)
        print("Scene name:", self.scene_name)
        print("Channel:", self.channel)
        print("Total frames:", len(self.frames))
        print("Keyframes:", keyframes)

        print(
            "Non-keyframes:",
            len(self.frames) - keyframes
        )

        print(
            f"Duration: {duration:.6f} s"
        )

        if len(intervals):

            median_dt = np.median(
                intervals
            )

            print(
                f"Median interval: "
                f"{median_dt * 1000:.3f} ms"
            )

            print(
                f"Minimum interval: "
                f"{intervals.min() * 1000:.3f} ms"
            )

            print(
                f"Maximum interval: "
                f"{intervals.max() * 1000:.3f} ms"
            )

            if median_dt > 0:

                print(
                    f"Estimated camera rate: "
                    f"{1.0 / median_dt:.3f} Hz"
                )


# ============================================================
# Standalone dataset validation
# ============================================================

def main():

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=(
            Path.home() /
            "dev/open3d_tutorial/data/nuscenes"
        )
    )

    parser.add_argument(
        "--scene",
        type=int,
        default=0
    )

    parser.add_argument(
        "--channel",
        default="CAM_FRONT"
    )

    args = parser.parse_args()

    dataset = NuScenesCameraDataset(

        root=args.dataset,

        scene_index=args.scene,

        channel=args.channel
    )

    dataset.print_summary()

    frame = dataset[0]

    print("\n=== First camera frame ===")

    print("Filename:", frame.filename)
    print("Timestamp:", frame.timestamp)
    print("Timestamp us:", frame.timestamp_us)
    print("Image shape:", frame.image.shape)
    print("Keyframe:", frame.is_keyframe)

    print("\nCamera intrinsic:")

    print(frame.intrinsic)

    print("\nT_ego_camera:")

    print(frame.T_ego_camera)

    print("\nT_world_ego:")

    print(frame.T_world_ego)

    print("\nT_world_camera:")

    print(frame.T_world_camera)

    print("\n=== First five frames ===")

    for i in range(min(5, len(dataset))):

        record = dataset.get_frame_info(i)

        print(
            f"Frame {i:3d}: "
            f"timestamp={record['timestamp']}, "
            f"keyframe={record['is_key_frame']}"
        )

    print("\nCamera dataset validation: PASS")


if __name__ == "__main__":

    main()

