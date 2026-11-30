import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from perception.bounding_box import BoundingBox3D

CATEGORIES = ('vehicle.car','vehicle.truck','vehicle.bus','vehicle.trailer','vehicle.construction')

def ground_truth(frame, config):
    boxes, ignored = [], []
    T = np.linalg.inv(frame.T_world_ego)
    for a in frame.annotations:
        if not any(a['category_name']==c or a['category_name'].startswith(c+'.') for c in CATEGORIES):
            continue
        w,l,h = a['size']
        q = a['rotation']
        R = T[:3,:3] @ Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()
        center = T[:3,:3] @ a['translation'] + T[:3,3]
        b = BoundingBox3D(center,l,w,h,np.arctan2(R[1,0],R[0,0]),a['num_lidar_pts'])
        target = boxes if np.all(center>=config.roi_min) and np.all(center<=config.roi_max) and b.num_points>0 else ignored
        target.append(b)
    return boxes, ignored

def match(pred, gt, gate):
    if not pred or not gt: return []
    d = np.linalg.norm(np.array([b.center[:2] for b in pred])[:,None,:]-np.array([b.center[:2] for b in gt])[None,:,:],axis=2)
    # Large penalty prioritizes maximum valid cardinality before distance.
    cost = np.where(d<=gate,d,(min(d.shape)+1)*(gate+1))
    i,j = linear_sum_assignment(cost)
    return [(int(a),int(b)) for a,b in zip(i,j) if d[a,b]<=gate]

def iou(a,b):
    p = cv2.convexHull(a.corners()[:4,:2].astype('float32'))
    q = cv2.convexHull(b.corners()[:4,:2].astype('float32'))
    area = max(0.,float(cv2.intersectConvexConvex(p,q)[0]))
    area = min(area,a.length*a.width,b.length*b.width)
    z = max(0.,min(a.center[2]+a.height/2,b.center[2]+b.height/2)-max(a.center[2]-a.height/2,b.center[2]-b.height/2))
    v = area*z
    return area/(a.length*a.width+b.length*b.width-area),v/(a.volume+b.volume-v)

def errors(a,b):
    bev,vol=iou(a,b)
    return dict(center_xy=float(np.linalg.norm(a.center[:2]-b.center[:2])),center_3d=float(np.linalg.norm(a.center-b.center)),length=abs(a.length-b.length),width=abs(a.width-b.width),height=abs(a.height-b.height),yaw_deg=float(np.degrees(abs((a.yaw-b.yaw+np.pi/2)%np.pi-np.pi/2))),bev_iou=bev,iou_3d=vol)
