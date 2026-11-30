import numpy as np
from perception.ground_geometry import ground_heights, analyze_ground_geometry


def main():
    points = np.array([[0,0,0.1],[2,0,0.7],[4,0,1.9]])
    plane = np.array([-0.1,0,1,0])
    expected = [0.1,0.5,1.5]
    np.testing.assert_allclose(ground_heights(points, plane), expected)
    np.testing.assert_allclose(ground_heights(points, -3*plane), expected)
    print('Sloped plane and coefficient invariance: PASS')
    g = analyze_ground_geometry(points, plane)
    np.testing.assert_allclose([g.height_min,g.height_max,g.height_mean,g.height_median,g.height_p05,g.height_p95,g.vertical_span,g.robust_vertical_span,g.ground_contact_ratio,g.below_ground_ratio], [0.1,1.5,0.7,0.5,0.14,1.4,1.4,1.26,1/3,0])
    print('Cluster statistics: PASS')
    g = analyze_ground_geometry([[0,0,-0.1],[0,0,0.2],[0,0,2]], [0,0,1,0])
    np.testing.assert_allclose([g.ground_contact_ratio,g.below_ground_ratio],[2/3,1/3])
    print('Ground proximity and negative heights: PASS')
    for p, q in [(np.empty((0,3)),plane),(points,[1,0,0,0]),(points,[0,0,0,0]),([[0,0,np.nan]],plane)]:
        try:
            analyze_ground_geometry(p,q)
        except ValueError:
            continue
        raise AssertionError('Invalid input accepted')
    print('Invalid inputs: PASS')
    print('All ground geometry tests: PASS')


if __name__ == '__main__':
    main()
