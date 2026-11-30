import numpy as np
from perception.bounding_box import BoundingBox3D
from perception.cluster_merger import merge_clusters
from perception.vehicle_profile import TRUCK_PROFILE

def record(i, lo, hi, accepted=False, partial=False, ground=False):
    p=np.array(np.meshgrid(*[np.linspace(a,b,4) for a,b in zip(lo,hi)])).reshape(3,-1).T
    return dict(cluster_id=i,points=p,box=BoundingBox3D.from_points(p),num_points=len(p),accepted=accepted,partial_candidate=partial,residual_ground=ground,profiles=['truck'] if accepted else [])

def main():
    a=record(0,[10,-1,0],[15,1,3],True)
    b=record(1,[10.5,-.8,3.2],[14.5,.8,3.3])
    c=record(2,[30,-1,0],[34,1,1],partial=True)
    d=record(3,[20,-1,0],[24,1,1])
    e=record(4,[10,-1,-.2],[15,1,-.1],ground=True)
    records=[a,b,c,d,e]
    merged,audit=merge_clusters(records,[TRUCK_PROFILE])
    assert len(merged)==4 and merged[0]['merged_from']==[0,1]
    assert merged[0]['num_points']==128 and a['num_points']==64
    assert np.isclose(merged[0]['box'].height,3.3)
    assert [r['cluster_id'] for r in merged]==[0,2,3,4]
    assert sum(r['num_points'] for r in merged)==320
    assert merge_clusters([], [TRUCK_PROFILE])==([],[])
    print('Cluster merger: PASS')

if __name__=='__main__':
    main()
