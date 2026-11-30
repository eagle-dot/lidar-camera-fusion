"""Overlapping distance-banded weighted DBSCAN."""
from dataclasses import dataclass
import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class DistanceBand:
    min_range: float
    max_range: float
    eps: float


DEFAULT_BANDS = (
    DistanceBand(0., 20., .50),
    DistanceBand(20., 40., .75),
    DistanceBand(40., float("inf"), 1.00),
)


class UnionFind:
    def __init__(self):
        self.parent = []
        self.rank = []

    def add(self):
        i = len(self.parent)
        self.parent.append(i)
        self.rank.append(0)
        return i

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


class AdaptiveDBSCAN:
    def __init__(self, bands=DEFAULT_BANDS, overlap=2.0,
                 min_points=5, vertical_weight=0.5,
                 min_shared_points=3):
        self.bands = tuple(bands)
        self.overlap = overlap
        self.min_points = min_points
        self.vertical_weight = vertical_weight
        self.min_shared_points = min_shared_points
        self.validate_config()

    def validate_config(self):
        if not self.bands:
            raise ValueError("No distance bands")
        if not np.isfinite(self.overlap) or self.overlap < 0:
            raise ValueError("Invalid overlap")
        if not 0 <= self.vertical_weight <= 1:
            raise ValueError("Invalid vertical weight")
        for value in (self.min_points, self.min_shared_points):
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError("Point thresholds must be positive integers")
        if self.bands[0].min_range != 0 or self.bands[-1].max_range != float("inf"):
            raise ValueError("Bands must cover all nonnegative ranges")
        for i, band in enumerate(self.bands):
            if not 0 <= band.min_range < band.max_range:
                raise ValueError("Invalid distance band")
            if not np.isfinite(band.eps) or band.eps <= 0:
                raise ValueError("Invalid epsilon")
            if i and band.min_range != self.bands[i-1].max_range:
                raise ValueError("Bands must be contiguous")

    def cluster_band(self, points, eps):
        if len(points) < self.min_points:
            return np.full(len(points), -1, dtype=np.int32)
        scaled = points.copy()
        scaled[:, 2] *= self.vertical_weight
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scaled))
        return np.asarray(cloud.cluster_dbscan(
            eps=eps, min_points=self.min_points, print_progress=False
        ), dtype=np.int32)

    def fit_predict(self, points):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected Nx3 points")
        if not np.isfinite(points).all():
            raise ValueError("Non-finite points")
        n = len(points)
        labels = np.full(n, -1, dtype=np.int32)
        if not n:
            return labels
        ranges = np.hypot(points[:, 0], points[:, 1])
        uf = UnionFind()
        memberships = [np.full(n, -1, dtype=np.int32) for _ in self.bands]
        # Cluster overlapping bands, retaining original indices.
        for i, band in enumerate(self.bands):
            lower = max(0., band.min_range - self.overlap)
            upper = band.max_range + self.overlap
            indices = np.flatnonzero((ranges >= lower) & (ranges < upper))
            local = self.cluster_band(points[indices], band.eps)
            for label in np.unique(local):
                if label >= 0:
                    memberships[i][indices[local == label]] = uf.add()
        # Reconcile clusters sharing enough original points.
        for i, a in enumerate(memberships):
            for b in memberships[i+1:]:
                shared = (a >= 0) & (b >= 0)
                if not shared.any():
                    continue
                pairs, counts = np.unique(np.column_stack((a[shared], b[shared])),
                                          axis=0, return_counts=True)
                for (u, v), count in zip(pairs, counts):
                    if count >= self.min_shared_points:
                        uf.union(int(u), int(v))
        # Prefer primary-band membership; recover noise from overlaps.
        owners = np.full(n, -1, dtype=np.int32)
        for band, membership in zip(self.bands, memberships):
            primary = (ranges >= band.min_range) & (ranges < band.max_range)
            owners[primary] = membership[primary]
        for membership in memberships:
            recover = (owners < 0) & (membership >= 0)
            owners[recover] = membership[recover]
        root_to_label = {}
        for i, owner in enumerate(owners):
            if owner >= 0:
                root = uf.find(int(owner))
                labels[i] = root_to_label.setdefault(root, len(root_to_label))
        return labels
