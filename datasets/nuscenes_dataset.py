from pathlib import Path
from dataclasses import dataclass
import argparse
import json
import numpy as np
from scipy.spatial.transform import Rotation


def transform(record):
    w, x, y, z = record['rotation']
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = record['translation']
    return T


@dataclass
class LidarFrame:
    index: int
    timestamp: float
    points: np.ndarray
    T_ego_lidar: np.ndarray
    T_world_ego: np.ndarray
    is_keyframe: bool
    annotations: list

    @property
    def T_world_lidar(self):
        return self.T_world_ego @ self.T_ego_lidar


class NuScenesDataset:
    def __init__(self, root, scene_index=0):
        self.root = Path(root)
        self.tables = {}
        for name in ('scene', 'sample', 'sample_data', 'sensor',
                     'calibrated_sensor', 'ego_pose', 'sample_annotation',
                     'instance', 'category'):
            with (self.root / 'v1.0-mini' / (name + '.json')).open() as f:
                self.tables[name] = {r['token']: r for r in json.load(f)}
        self.scenes = list(self.tables['scene'].values())
        self.scene = self.scenes[scene_index]
        self.records = []
        sample_tokens = set()
        token = self.scene['first_sample_token']
        while token:
            sample_tokens.add(token)
            token = self.tables['sample'][token]['next']
        for record in self.tables['sample_data'].values():
            if record['sample_token'] not in sample_tokens:
                continue
            cal = self.tables['calibrated_sensor'][record['calibrated_sensor_token']]
            if self.tables['sensor'][cal['sensor_token']]['channel'] == 'LIDAR_TOP':
                self.records.append(record)
        self.records.sort(key=lambda r: r['timestamp'])
        if not self.records:
            raise ValueError('No LiDAR records for scene')
        self.annotations = {}
        for ann in self.tables['sample_annotation'].values():
            if ann['sample_token'] in sample_tokens:
                ann = dict(ann)
                instance = self.tables['instance'][ann['instance_token']]
                ann['category_name'] = self.tables['category'][instance['category_token']]['name']
                self.annotations.setdefault(ann['sample_token'], []).append(ann)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        points = np.fromfile(self.root / r['filename'], dtype='<f4').reshape(-1, 5)
        return LidarFrame(index, r['timestamp'] * 1e-6, points,
                          transform(self.tables['calibrated_sensor'][r['calibrated_sensor_token']]),
                          transform(self.tables['ego_pose'][r['ego_pose_token']]),
                          r['is_key_frame'],
                          self.annotations.get(r['sample_token'], []) if r['is_key_frame'] else [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.home() / 'dev/open3d_tutorial/data/nuscenes')
    parser.add_argument('--scene', type=int, default=0)
    args = parser.parse_args()
    ds = NuScenesDataset(args.root, args.scene)
    for i, s in enumerate(ds.scenes):
        print(i, s['name'], s['nbr_samples'], s['description'])
    times = np.array([r['timestamp'] for r in ds.records], dtype=np.int64)
    dt = np.diff(times) * 1e-6
    print('\nSelected scene:', ds.scene['name'])
    print('LiDAR frames:', len(ds))
    print('Keyframes:', sum(r['is_key_frame'] for r in ds.records))
    if len(dt):
        print('Duration (s):', (times[-1]-times[0])*1e-6)
        print('Median interval (s):', np.median(dt))
        print('Nonpositive intervals:', np.sum(dt <= 0))
    frame = ds[0]
    print('First frame shape:', frame.points.shape)
    print('XYZ min:', frame.points[:, :3].min(axis=0))
    print('XYZ max:', frame.points[:, :3].max(axis=0))
    print('T_ego_lidar:\n', frame.T_ego_lidar)
    print('T_world_ego:\n', frame.T_world_ego)
    print('T_world_lidar:\n', frame.T_world_lidar)
    key = next((i for i,r in enumerate(ds.records) if r['is_key_frame']), None)
    if key is not None:
        print('First keyframe annotations:', len(ds[key].annotations))
    missing = [r['filename'] for r in ds.records if not (ds.root / r['filename']).is_file()]
    print('Missing LiDAR files:', len(missing))
    if missing:
        raise FileNotFoundError(missing[0])


if __name__ == '__main__':
    main()
