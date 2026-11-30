import numpy as np
import open3d as o3d
from perception.lidar_detector import DetectorConfig, LidarObjectDetector


def main():
    # Two dense horizontal layers separated by 0.84 m.
    # A separate object is 3 m away horizontally.
    layer = np.array([[x, y, 1.] for x in (10., 10.1, 10.2)
                      for y in (0., .1, .2)])
    points = np.vstack([layer, layer + [0, 0, .84],
                        layer + [0, 3, 0]])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    for weight, expected in [(1., 3), (.5, 2), (.3, 2), (0., 2)]:
        detector = LidarObjectDetector(DetectorConfig(dbscan_vertical_weight=weight))
        labels = detector.cluster_objects(cloud)
        assert np.all(labels >= 0)
        assert len(np.unique(labels)) == expected
        assert labels[0] != labels[18]
        assert (labels[0] == labels[9]) == (weight != 1.)
        np.testing.assert_array_equal(np.asarray(cloud.points), points)
        if weight != 1.:
            merged = points[labels == labels[0]]
            np.testing.assert_allclose(np.ptp(merged[:, 2]), .84)
        print(f"weight={weight}: PASS ({expected} clusters)")
    print("Weighted DBSCAN tests: COMPLETE")


if __name__ == "__main__":
    main()
