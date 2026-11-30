"""Ground-relative features in ego coordinates; no detection filtering."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GroundGeometry:
    height_min: float
    height_max: float
    height_mean: float
    height_median: float
    height_p05: float
    height_p95: float
    vertical_span: float
    robust_vertical_span: float
    ground_contact_ratio: float
    below_ground_ratio: float


def ground_heights(points, plane):
    points = np.asarray(points, dtype=float)
    plane = np.asarray(plane, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite Nx3 points')
    if plane.shape != (4,) or not np.isfinite(plane).all():
        raise ValueError('Expected finite ground plane coefficients')
    norm = np.linalg.norm(plane[:3])
    if norm == 0 or abs(plane[2]) / norm < 0.85:
        raise ValueError('Invalid ground plane orientation')
    return points[:, 2] + (points[:, :2] @ plane[:2] + plane[3]) / plane[2]


def analyze_ground_geometry(points, plane, contact_threshold=0.30):
    if not np.isfinite(contact_threshold) or contact_threshold < 0:
        raise ValueError('Invalid contact threshold')
    h = ground_heights(points, plane)
    if not len(h):
        raise ValueError('Empty cluster')
    p05, median, p95 = np.percentile(h, [5, 50, 95])
    return GroundGeometry(
        float(h.min()), float(h.max()), float(h.mean()), float(median),
        float(p05), float(p95), float(np.ptp(h)), float(p95-p05),
        float(np.mean(np.abs(h) <= contact_threshold)),
        float(np.mean(h < 0)))
