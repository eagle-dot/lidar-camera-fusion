import numpy as np
from fusion.object_association import associate,iou_matrix
from examples.evaluate_fusion import corners

def main():
    a=[0,0,10,10]; b=[5,0,15,10]; c=[20,0,30,10]
    np.testing.assert_allclose(iou_matrix([a],[a,b,c]),[[1,1/3,0]])
    assert associate([a,c],[c,a])==[(0,1,1.),(1,0,1.)]
    assert associate([a],[b],.4)==[]
    assert associate([], [a])==[] and associate([a],[])==[]
    assert len(associate([a,a],[a]))==1
    x=corners(dict(size=[2,4,6],rotation=[1,0,0,0],translation=[10,20,30])); np.testing.assert_allclose(x.mean(axis=0),[10,20,30]); np.testing.assert_allclose(np.ptp(x,axis=0),[4,2,6])
    print('Object association: PASS')
if __name__=='__main__': main()
