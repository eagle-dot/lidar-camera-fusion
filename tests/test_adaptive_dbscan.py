import numpy as np
from perception.adaptive_dbscan import AdaptiveDBSCAN, DistanceBand


def count_clusters(labels):
    return len(np.unique(labels[labels >= 0]))


def make_grid(center, spacing, nx=5, ny=5):
    x, y = np.meshgrid(np.arange(nx)*spacing, np.arange(ny)*spacing)
    return np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) + center


def test_empty():
    assert AdaptiveDBSCAN().fit_predict(np.empty((0, 3))).shape == (0,)
    print("Empty input: PASS")


def test_noise():
    points = np.array([[5.,0,1],[10.,0,1],[30.,0,1],[50.,0,1]])
    assert np.all(AdaptiveDBSCAN().fit_predict(points) == -1)
    print("Isolated noise: PASS")


def test_distance_adaptation():
    points = np.vstack([make_grid([10,0,1], .2), make_grid([30,0,1], .6),
                        make_grid([50,0,1], .85)])
    fixed = AdaptiveDBSCAN(bands=(DistanceBand(0., float("inf"), .5),)).fit_predict(points)
    adaptive = AdaptiveDBSCAN().fit_predict(points)
    print("Fixed clusters:", count_clusters(fixed), "noise:", np.count_nonzero(fixed < 0))
    print("Adaptive clusters:", count_clusters(adaptive), "noise:", np.count_nonzero(adaptive < 0))
    assert count_clusters(fixed) == 1
    assert count_clusters(adaptive) == 3
        # Near cluster: all 25 points are clustered.
    assert np.count_nonzero(adaptive[:25] < 0) == 0

    # Medium cluster: four corner points are noise.
    assert np.count_nonzero(adaptive[25:50] < 0) == 4

    # Far cluster: four corner points are noise.
    assert np.count_nonzero(adaptive[50:75] < 0) == 4

    # Total expected noise.
    assert np.count_nonzero(adaptive < 0) == 8
    print("Distance adaptation: PASS")


def test_boundary_merge():
    for boundary in (20., 40.):
        points = make_grid([boundary-1.5,0,1], .25, nx=17, ny=5)
        separate = AdaptiveDBSCAN(overlap=0.).fit_predict(points)
        merged = AdaptiveDBSCAN(overlap=2.).fit_predict(points)
        assert count_clusters(separate) == 2
        assert count_clusters(merged) == 1
        assert len(merged) == len(points) and np.all(merged >= 0)
        print(f"Boundary {boundary:g} m: PASS")


def test_vertical_weight():
    lower = make_grid([30,0,1], .2)
    upper = lower + [0,0,1]
    points = np.vstack((lower, upper))
    assert count_clusters(AdaptiveDBSCAN(vertical_weight=1.).fit_predict(points)) == 2
    assert count_clusters(AdaptiveDBSCAN(vertical_weight=.5).fit_predict(points)) == 1
    print("Vertical weighting: PASS")


def test_input_unchanged():
    points = make_grid([30,0,1], .2)
    original = points.copy()
    AdaptiveDBSCAN().fit_predict(points)
    np.testing.assert_array_equal(points, original)
    print("Input geometry preserved: PASS")


def main():
    test_empty()
    test_noise()
    test_distance_adaptation()
    test_boundary_merge()
    test_vertical_weight()
    test_input_unchanged()
    print("All adaptive DBSCAN tests: PASS")


if __name__ == "__main__":
    main()
