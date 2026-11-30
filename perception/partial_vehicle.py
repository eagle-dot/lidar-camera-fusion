"""Experimental surface candidate classification; does not infer missing dimensions."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class PartialVehicleProfile:
    min_distance: float = 25.0
    min_points: int = 8
    min_major: float = 1.2
    max_major: float = 3.5
    max_minor: float = 0.5
    min_span: float = 0.5
    min_p95: float = 0.8
    max_p95: float = 4.5
    min_p05: float = 0.2

    def rejection_reasons(self, box, geometry):
        if box is None or not geometry:
            return ['missing_geometry']
        p05 = geometry['height_p05']
        p95 = geometry['height_p95']
        span = geometry['robust_vertical_span']
        distance = math.hypot(*box.center[:2])
        major, minor = max(box.length, box.width), min(box.length, box.width)
        if not all(math.isfinite(v) for v in (p05,p95,span,distance,major,minor)):
            return ['invalid_geometry']
        checks = [(distance >= self.min_distance,'distance_small'),
                  (box.num_points >= self.min_points,'too_few_points'),
                  (self.min_major <= major <= self.max_major,'major_span'),
                  (0 <= minor <= self.max_minor,'minor_span'),
                  (span >= self.min_span,'vertical_span_small'),
                  (self.min_p95 <= p95 <= self.max_p95,'p95_height'),
                  (p05 >= self.min_p05,'p05_height')]
        return [reason for passed, reason in checks if not passed]


def is_residual_ground(g):
    return bool(g and g['height_p95'] <= .4 and g['height_p05'] >= -.3
                and g['robust_vertical_span'] <= .2)
