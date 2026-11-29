
from dataclasses import dataclass

import numpy as np


# ============================================================
# Synchronization result
# ============================================================

@dataclass
class SyncMatch:

    reference_index: int

    target_index: int

    reference_timestamp_us: int

    target_timestamp_us: int | None

    offset_us: int | None

    valid: bool

    @property
    def offset_ms(self):

        if self.offset_us is None:
            return None

        return self.offset_us / 1000.0


# ============================================================
# Timestamp synchronizer
# ============================================================

class TimestampSynchronizer:

    def __init__(
        self,
        reference_timestamps,
        target_timestamps
    ):

        self.reference = np.asarray(
            reference_timestamps,
            dtype=np.int64
        )

        self.target = np.asarray(
            target_timestamps,
            dtype=np.int64
        )

        self.validate_timestamps(
            self.reference,
            "reference"
        )

        self.validate_timestamps(
            self.target,
            "target"
        )

    @staticmethod
    def validate_timestamps(timestamps, name):

        if timestamps.ndim != 1:

            raise ValueError(
                f"{name} timestamps must be 1D"
            )

        if len(timestamps) == 0:

            raise ValueError(
                f"{name} timestamps are empty"
            )

        if np.any(np.diff(timestamps) < 0):

            raise ValueError(
                f"{name} timestamps are not sorted"
            )

    # --------------------------------------------------------
    # Construct a synchronization result
    # --------------------------------------------------------

    def make_match(
        self,
        reference_index,
        target_index,
        max_offset_us
    ):

        reference_time = int(
            self.reference[reference_index]
        )

        if target_index < 0:

            return SyncMatch(
                reference_index=reference_index,
                target_index=-1,
                reference_timestamp_us=reference_time,
                target_timestamp_us=None,
                offset_us=None,
                valid=False
            )

        target_time = int(
            self.target[target_index]
        )

        offset = (
            target_time - reference_time
        )

        return SyncMatch(

            reference_index=reference_index,

            target_index=int(target_index),

            reference_timestamp_us=reference_time,

            target_timestamp_us=target_time,

            offset_us=offset,

            valid=abs(offset) <= max_offset_us
        )

    # --------------------------------------------------------
    # Nearest-neighbor matching
    # --------------------------------------------------------

    def match_nearest(
        self,
        max_offset_us=50000
    ):

        if max_offset_us < 0:
            raise ValueError("Negative offset limit")

        matches = []

        indices = np.searchsorted(
            self.target,
            self.reference,
            side="left"
        )

        for i, index in enumerate(indices):

            timestamp = self.reference[i]

            left = index - 1

            right = index

            if left < 0:

                best = right

            elif right >= len(self.target):

                best = left

            else:

                left_error = abs(
                    timestamp -
                    self.target[left]
                )

                right_error = abs(
                    self.target[right] -
                    timestamp
                )

                # Prefer the earlier timestamp
                # when both errors are equal.

                if left_error <= right_error:

                    best = left

                else:

                    best = right

            match = self.make_match(
                i,
                best,
                max_offset_us
            )

            matches.append(match)

        return matches

    # --------------------------------------------------------
    # Causal matching
    # --------------------------------------------------------

    def match_causal(
        self,
        max_offset_us=50000
    ):

        if max_offset_us < 0:
            raise ValueError("Negative offset limit")

        indices = np.searchsorted(

            self.target,

            self.reference,

            side="right"

        ) - 1

        return [

            self.make_match(
                i,
                index,
                max_offset_us
            )

            for i, index in enumerate(indices)
        ]


# ============================================================
# Statistics
# ============================================================

def print_statistics(matches, title):

    valid = [
        match
        for match in matches
        if match.valid
    ]

    rejected = (
        len(matches) - len(valid)
    )

    print(f"\n=== {title} ===")

    print("Reference frames:", len(matches))
    print("Accepted matches:", len(valid))
    print("Rejected matches:", rejected)

    print(
        f"Match rate: "
        f"{100.0 * len(valid) / len(matches):.2f}%"
    )

    if not valid:
        return

    offsets = np.asarray(

        [m.offset_ms for m in valid],

        dtype=np.float64
    )

    absolute = np.abs(offsets)

    unique_targets = len({

        m.target_index

        for m in valid
    })

    print("Unique target frames:", unique_targets)

    print(
        "Repeated target usage:",
        len(valid) - unique_targets
    )

    print(
        "Future target frames:",
        np.count_nonzero(offsets > 0)
    )

    print(
        "Past target frames:",
        np.count_nonzero(offsets < 0)
    )

    print(
        "Exact timestamp matches:",
        np.count_nonzero(offsets == 0)
    )

    print("\nSigned offset (target - reference):")

    print(f"  Mean: {offsets.mean():.3f} ms")
    print(f"  Min:  {offsets.min():.3f} ms")
    print(f"  Max:  {offsets.max():.3f} ms")

    print("\nAbsolute timestamp error:")

    print(f"  Mean: {absolute.mean():.3f} ms")

    print(
        f"  P50:  "
        f"{np.percentile(absolute, 50):.3f} ms"
    )

    print(
        f"  P95:  "
        f"{np.percentile(absolute, 95):.3f} ms"
    )

    print(
        f"  P99:  "
        f"{np.percentile(absolute, 99):.3f} ms"
    )

    print(f"  Max:  {absolute.max():.3f} ms")


# ============================================================
# Standalone unit test
# ============================================================

def main():

    lidar = np.array([

        0, 50, 100, 150, 200, 250, 300

    ]) * 1000

    camera = np.array([

        10, 90, 175, 260

    ]) * 1000

    synchronizer = TimestampSynchronizer(
        lidar,
        camera
    )

    nearest = synchronizer.match_nearest(
        max_offset_us=50000
    )

    causal = synchronizer.match_causal(
        max_offset_us=50000
    )

    assert [
        m.target_index for m in nearest
    ] == [0, 0, 1, 2, 2, 3, 3]

    assert [
        m.target_index for m in causal
    ] == [-1, 0, 1, 1, 2, 2, 3]

    assert all(
        m.offset_us <= 0
        for m in causal
        if m.valid
    )

    print_statistics(
        nearest,
        "Nearest neighbor"
    )

    print_statistics(
        causal,
        "Causal matching"
    )

    print("\nTimestamp synchronizer unit test: PASS")


if __name__ == "__main__":

    main()

