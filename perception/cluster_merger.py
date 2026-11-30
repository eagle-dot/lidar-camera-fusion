"""Conservative diagnostic-only fragment merging; original labels remain intact."""
from dataclasses import dataclass
import numpy as np
from perception.bounding_box import BoundingBox3D

@dataclass(frozen=True)
class MergeConfig:
    horizontal_gap: float = .75
    vertical_gap: float = .60
    yaw_deg: float = 30.
    volume_ratio: float = 1.5
    center_shift: float = .75
    min_points: int = 5


def evaluate(anchor, fragment, profiles, cfg=MergeConfig()):
    a, b = anchor['box'], fragment['box']
    if b is None or fragment['accepted'] or fragment['partial_candidate'] or fragment['residual_ground']:
        return None, 'protected_or_invalid', None
    if b.num_points < cfg.min_points:
        return None, 'too_few_points', None
    # Fragment footprint projected onto anchor axes; conservative gap proxy.
    local = (b.corners() - a.center) @ a.rotation_matrix()
    half = a.dimensions / 2
    gaps = np.maximum(0, np.maximum(local.min(axis=0)-half, -half-local.max(axis=0)))
    gap = float(np.linalg.norm(gaps[:2]))
    if gap > cfg.horizontal_gap or gaps[2] > cfg.vertical_gap:
        return None, 'gap', gap
    yaw = abs((b.yaw-a.yaw+np.pi/2)%np.pi-np.pi/2)
    if b.length / b.width >= 1.5 and np.degrees(yaw) > cfg.yaw_deg:
        return None, 'orientation', gap
    points = np.concatenate((anchor['points'], fragment['points']))
    box = BoundingBox3D.from_points(points)
    if not any(p.name in anchor['profiles'] and p.matches(box) for p in profiles):
        return None, 'profile', gap
    if box.volume / a.volume > cfg.volume_ratio:
        return None, 'volume', gap
    if np.linalg.norm(box.center-a.center) > cfg.center_shift:
        return None, 'center_shift', gap
    return box, 'eligible', gap


def merge_clusters(records, profiles, cfg=MergeConfig()):
    """One fragment per original anchor per pass; deterministic greedy matching."""
    candidates, audit = [], []
    for a in records:
        if not a['accepted'] or a['residual_ground']:
            continue
        for b in records:
            if b['accepted'] or b['partial_candidate'] or b['residual_ground']:
                continue
            box, reason, gap = evaluate(a,b,profiles,cfg)
            row = dict(anchor=a['cluster_id'], fragment=b['cluster_id'], reason=reason, horizontal_gap=gap)
            audit.append(row)
            if box is not None:
                candidates.append((gap, a['cluster_id'], b['cluster_id'], a,b,box,row))
    used, replacements = set(), {}
    for _, aid,bid,a,b,box,row in sorted(candidates,key=lambda x:x[:3]):
        if aid in used or bid in used:
            row['reason']='assignment_conflict'
            continue
        used.update((aid,bid))
        r=dict(a, box=box, points=np.concatenate((a['points'],b['points'])), num_points=box.num_points,
               profiles=[p.name for p in profiles if p.matches(box)], merged_from=[aid,bid])
        replacements[aid]=r
        row['reason']='merged'
    return [replacements.get(r['cluster_id'],dict(r)) for r in records if r['cluster_id'] not in used or r['cluster_id'] in replacements], audit
