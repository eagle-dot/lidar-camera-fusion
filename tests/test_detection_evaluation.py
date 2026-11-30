from types import SimpleNamespace
import numpy as np
from perception.bounding_box import BoundingBox3D
from evaluation.metrics import ground_truth,match,iou,errors

def main():
    a=BoundingBox3D(np.array([10.,0.,1.]),4,2,2,0)
    b=BoundingBox3D(np.array([12.,0.,1.]),4,2,2,0)
    np.testing.assert_allclose(iou(a,a),[1,1]);np.testing.assert_allclose(iou(a,b),[1/3,1/3]);assert match([a,b],[a],1)==[(0,0)];assert match([], [a],1)==[];assert match([b],[a],1)==[]
    T=np.eye(4);T[:3,3]=[100,20,0]
    f=SimpleNamespace(T_world_ego=T,annotations=[dict(category_name='vehicle.car',size=[2,4,2],rotation=[1,0,0,0],translation=[110,20,1],num_lidar_pts=5)])
    gt,ignored=ground_truth(f,SimpleNamespace(roi_min=(0,-15,-1.5),roi_max=(60,15,4)))
    assert len(gt)==1 and not ignored;np.testing.assert_allclose(gt[0].center,a.center);assert errors(a,gt[0])['iou_3d']==1
    print('Ground truth, IoU and matching: PASS')
if __name__=='__main__':main()
