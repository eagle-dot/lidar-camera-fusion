from types import SimpleNamespace
from perception.partial_vehicle import PartialVehicleProfile, is_residual_ground


def main():
    p = PartialVehicleProfile()
    box = SimpleNamespace(center=[36.77,2.16,1.43], length=1.685,width=.126,num_points=15)
    g = dict(height_p05=.907,height_p95=1.772,robust_vertical_span=.865)
    assert not p.rejection_reasons(box,g)
    print('Distant surface: PASS')
    box.center = [10,0,1]
    assert 'distance_small' in p.rejection_reasons(box,g)
    box.center = [36.77,2.16,1.43]
    box.num_points = 7
    assert 'too_few_points' in p.rejection_reasons(box,g)
    box.num_points = 15
    box.width = .7
    assert 'minor_span' in p.rejection_reasons(box,g)
    assert is_residual_ground(dict(height_p05=-.192,height_p95=-.147,robust_vertical_span=.045))
    assert not is_residual_ground(g)
    assert p.rejection_reasons(None,g)
    assert p.rejection_reasons(box,{})
    print('Rejection and ground checks: PASS')
    print('All partial vehicle tests: PASS')

if __name__ == '__main__':
    main()
