from dataclasses import dataclass

import numpy as np


BOX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),

    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),

    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7)
)


@dataclass
class BoundingBox3D:

    center: np.ndarray

    length: float
    width: float
    height: float

    yaw: float

    num_points: int = 0

    def __post_init__(self):

        self.center = np.asarray(
            self.center,
            dtype=np.float64
        ).copy()

        self.length = float(self.length)
        self.width = float(self.width)
        self.height = float(self.height)
        self.yaw = float(self.yaw)

        if self.center.shape != (3,):
            raise ValueError(
                "Center must have shape (3,)"
            )

        if not np.isfinite(self.center).all():
            raise ValueError(
                "Non-finite center"
            )

        if not np.isfinite(
            self.dimensions
        ).all():
            raise ValueError(
                "Non-finite dimensions"
            )

        if np.any(self.dimensions <= 0):
            raise ValueError(
                "Dimensions must be positive"
            )

        if not np.isfinite(self.yaw):
            raise ValueError(
                "Non-finite yaw"
            )

        if (
            not isinstance(
                self.num_points,
                (int, np.integer)
            )
            or self.num_points < 0
        ):
            raise ValueError(
                "Invalid point count"
            )

        # Normalize yaw to [-pi, pi).

        self.yaw = (
            (self.yaw + np.pi)
            % (2 * np.pi)
            - np.pi
        )

    @property
    def dimensions(self):

        return np.array([
            self.length,
            self.width,
            self.height
        ], dtype=np.float64)

    @property
    def volume(self):

        return (
            self.length
            * self.width
            * self.height
        )

    @property
    def distance(self):

        return float(
            np.linalg.norm(self.center)
        )

    @property
    def z_min(self):

        return (
            self.center[2]
            - self.height / 2
        )

    @property
    def z_max(self):

        return (
            self.center[2]
            + self.height / 2
        )

    @property
    def footprint(self):

        return self.corners()[:4, :2]

    def rotation_matrix(self):

        c = np.cos(self.yaw)
        s = np.sin(self.yaw)

        return np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ], dtype=np.float64)

    def corners(self):

        l = self.length / 2
        w = self.width / 2
        h = self.height / 2

        local = np.array([

            [ l,  w, -h],
            [-l,  w, -h],
            [-l, -w, -h],
            [ l, -w, -h],

            [ l,  w,  h],
            [-l,  w,  h],
            [-l, -w,  h],
            [ l, -w,  h]

        ], dtype=np.float64)

        R = self.rotation_matrix()

        return (
            local @ R.T
            + self.center
        )

    @classmethod
    def from_points(cls, points):
        """
        Estimate an upright oriented bounding box
        using PCA in the XY plane.

        Input points must be expressed in a
        Z-up coordinate system, normally ego.

        Yaw represents an orientation axis,
        not a confirmed vehicle heading.
        """

        points = np.asarray(
            points,
            dtype=np.float64
        )

        if (
            points.ndim != 2
            or points.shape[1] != 3
        ):
            raise ValueError(
                "Expected Nx3 points"
            )

        if len(points) < 3:
            raise ValueError(
                "At least three points required"
            )

        if not np.isfinite(points).all():
            raise ValueError(
                "Non-finite input points"
            )

        xy = points[:, :2]

        mean = xy.mean(axis=0)

        centered = xy - mean

        covariance = (
            centered.T @ centered
            / (len(points) - 1)
        )

        eigenvalues, eigenvectors = (
            np.linalg.eigh(covariance)
        )

        # eigh returns eigenvalues in
        # ascending order.

        axis = eigenvectors[:, -1]

        R = np.column_stack((
            axis,
            [-axis[1], axis[0]]
        ))

        local = centered @ R

        lo = local.min(axis=0)
        hi = local.max(axis=0)

        length, width = hi - lo

        center_xy = (
            mean + R @ ((lo + hi) / 2)
        )

        z_min = points[:, 2].min()
        z_max = points[:, 2].max()

        height = z_max - z_min

        center = np.array([
            center_xy[0],
            center_xy[1],
            (z_min + z_max) / 2
        ])

        yaw = np.arctan2(
            axis[1],
            axis[0]
        )

        # Ensure length is the longer
        # horizontal dimension.

        if width > length:

            length, width = width, length

            yaw += np.pi / 2

        # Canonical PCA orientation:
        # [-pi/2, pi/2).

        yaw = (
            (yaw + np.pi / 2)
            % np.pi
            - np.pi / 2
        )

        return cls(
            center=center,
            length=length,
            width=width,
            height=height,
            yaw=yaw,
            num_points=len(points)
        )
