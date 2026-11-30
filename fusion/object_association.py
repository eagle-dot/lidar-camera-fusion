"""Detector-independent, gated one-to-one image association."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    a=np.asarray(a,dtype=float).reshape(-1,4); b=np.asarray(b,dtype=float).reshape(-1,4)
    for x in (a,b):
        if not np.isfinite(x).all() or np.any(x[:,2:]<=x[:,:2]):
            raise ValueError('Invalid xyxy box')
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(axis=2)
    union=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)[None,:]-inter
    return inter/union


def associate(a,b,gate=.3):
    if not 0<gate<=1: raise ValueError('Invalid IoU gate')
    m=iou_matrix(a,b)
    i,j=linear_sum_assignment(np.where(m>=gate,1-m,min(m.shape)+1.))
    return [(int(x),int(y),float(m[x,y])) for x,y in zip(i,j) if m[x,y]>=gate]
