from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleProfile:

    name: str

    min_length: float
    max_length: float

    min_width: float
    max_width: float

    min_height: float
    max_height: float

    min_points: int

    def rejection_reasons(self, box):

        reasons = []

        checks = [

            ("length_small",
             box.length < self.min_length),

            ("length_large",
             box.length > self.max_length),

            ("width_small",
             box.width < self.min_width),

            ("width_large",
             box.width > self.max_width),

            ("height_small",
             box.height < self.min_height),

            ("height_large",
             box.height > self.max_height),

            ("too_few_points",
             box.num_points < self.min_points)
        ]

        for reason, failed in checks:

            if failed:

                reasons.append(reason)

        return reasons

    def matches(self, box):

        return not self.rejection_reasons(box)


TRUCK_PROFILE = VehicleProfile(

    name="truck",

    min_length=4.0,
    max_length=18.0,

    min_width=1.8,
    max_width=3.5,

    min_height=2.0,
    max_height=4.5,

    min_points=30
)
