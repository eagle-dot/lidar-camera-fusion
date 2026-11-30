import numpy as np

from perception.bounding_box import BoundingBox3D

from perception.lidar_detector import (
    DetectorConfig,
    LidarObjectDetector
)


def create_box(dimensions, num_points):

    length, width, height = dimensions

    return BoundingBox3D(

        center=[20, 0, height / 2],

        length=length,

        width=width,

        height=height,

        yaw=0.0,

        num_points=num_points
    )


def main():

    baseline = LidarObjectDetector()

    extended = LidarObjectDetector(

        DetectorConfig(
            enable_truck_profile=True
        )
    )

    cases = [

        (
            "Passenger vehicle",
            (4.5, 1.8, 1.5),
            100,
            True,
            True
        ),

        (
            "Real truck C22",
            (4.956085, 2.346011, 3.157739),
            216,
            False,
            True
        ),

        (
            "Large cluster C24",
            (11.91, 2.81, 3.48),
            344,
            False,
            True
        ),

        (
            "Thin roadside barrier",
            (7.33, 0.39, 0.97),
            94,
            False,
            False
        ),

        (
            "Sparse scan line C17",
            (1.685, 0.054, 0.010),
            9,
            False,
            False
        ),

        (
            "Truck fragment C23",
            (4.084, 1.257, 0.247),
            27,
            False,
            False
        ),

        (
            "Truck with insufficient points",
            (5.0, 2.4, 3.2),
            20,
            False,
            False
        )
    ]

    for (
        name,
        dimensions,
        num_points,
        expected_baseline,
        expected_extended
    ) in cases:

        box = create_box(
            dimensions,
            num_points
        )

        result_baseline = (
            baseline.is_vehicle_candidate(box)
        )

        result_extended = (
            extended.is_vehicle_candidate(box)
        )

        assert (
            result_baseline == expected_baseline
        ), name

        assert (
            result_extended == expected_extended
        ), name

        print(f"\n{name}: PASS")

        print("Dimensions:", box.dimensions)

        print("Baseline:", result_baseline)

        print("Extended:", result_extended)

        print(
            "Profiles:",
            extended.matching_profiles(box)
        )

    print("\nVehicle profile tests: COMPLETE")


if __name__ == "__main__":

    main()
