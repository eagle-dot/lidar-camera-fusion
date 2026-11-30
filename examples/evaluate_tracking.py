"""Internal class-agnostic keyframe tracking benchmark, not official nuScenes metrics."""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


def associate(p, g, gate):
    p=np.asarray(p).reshape(-1,2); g=np.asarray(g).reshape(-1,2)
    d=np.linalg.norm(p[:,None]-g[None,:],axis=2)
    i,j=linear_sum_assignment(np.where(d<=gate,d,(min(d.shape)+1)*(gate+1)))
    return [(int(a),int(b)) for a,b in zip(i,j) if d[a,b]<=gate]


def identity_counts(counts, npred, ngt):
    p=sorted({a for a,b in counts}); g=sorted({b for a,b in counts})
    mat=np.array([[counts[a,b] for b in g] for a in p],dtype=int).reshape(len(p),len(g))
    i,j=linear_sum_assignment(-mat)
    tp=int(mat[i,j].sum())
    return tp,npred-tp,ngt-tp


def reference_velocity(a,tables):
    anns=tables['sample_annotation']; samples=tables['sample']
    left=anns[a['prev']] if a['prev'] else a
    right=anns[a['next']] if a['next'] else a
    dt=(samples[right['sample_token']]['timestamp']-samples[left['sample_token']]['timestamp'])*1e-6
    if not 0<dt<=1.5: return None
    return (np.asarray(right['translation'])-np.asarray(left['translation']))[:2]/dt


def stats(values):
    x=np.asarray(values,dtype=float)
    return dict(n=len(x),mae=float(np.mean(abs(x))),rmse=float(np.sqrt(np.mean(x*x))),p95=float(np.percentile(abs(x),95))) if len(x) else dict(n=0,mae=None,rmse=None,p95=None)


def summarize(c, rows, times, elapsed):
    ratio=lambda a,b: a/b if b else None
    return dict(**dict(c),mota=1-(c['fp']+c['fn']+c['switches'])/c['gt'] if c['gt'] else None,idf1=ratio(2*c['idtp'],2*c['idtp']+c['idfp']+c['idfn']),motp_center_m=ratio(sum(r['center_error'] for r in rows),c['tp']),position=stats([r['center_error'] for r in rows]),speed_mps=stats([r['speed_error'] for r in rows if r['speed_error'] is not None]),vx_mps=stats([r['vx_error'] for r in rows if r['vx_error'] is not None]),vy_mps=stats([r['vy_error'] for r in rows if r['vy_error'] is not None]),stationary_estimated_speed=stats([r['speed'] for r in rows if r['gt_speed'] is not None and r['gt_speed']<=.2]),moving_speed_mps=stats([r['speed_error'] for r in rows if r['gt_speed'] is not None and r['gt_speed']>.2]),fps=ratio(len(times),elapsed),mean_processing_ms=float(np.mean(times)),p95_processing_ms=float(np.percentile(times,95)))


def run_scene(root,index,gate,limit):
    import open3d as o3d
    from datasets.nuscenes_dataset import NuScenesDataset
    from perception.lidar_detector import DetectorConfig,LidarObjectDetector
    from fusion.transformations import transform_points
    from evaluation.metrics import CATEGORIES
    from tracking.tracker import Tracker
    ds=NuScenesDataset(root,index); cfg=DetectorConfig(enable_truck_profile=True,dbscan_vertical_weight=.5); det=LidarObjectDetector(cfg); tracker=Tracker()
    c=Counter({k:0 for k in ('gt','pred','tp','fp','fn','ignored','switches','fragments','idtp','idfp','idfn','keyframes')}); counts=Counter(); last={}; missed=set(); rows=[]; times=[]; start=time.perf_counter()
    for i in range(min(len(ds),limit or len(ds))):
        tick=time.perf_counter(); f=ds[i]; o3d.utility.random.seed(42)
        d=det.detect(transform_points(f.points[:,:3],f.T_ego_lidar)); centers=np.asarray([b.center for b in d.boxes]).reshape(-1,3)
        world=transform_points(centers,f.T_world_ego); tracker.update(f.timestamp,world[:,:2]); times.append((time.perf_counter()-tick)*1000)
        if not f.is_keyframe: continue
        c['keyframes']+=1; inv=np.linalg.inv(f.T_world_ego); gt=[]; ignored=[]
        for a in f.annotations:
            if not any(a['category_name']==k or a['category_name'].startswith(k+'.') for k in CATEGORIES): continue
            pos=np.asarray(a['translation']); ego=inv[:3,:3]@pos+inv[:3,3]
            (gt if np.all(ego>=cfg.roi_min) and np.all(ego<=cfg.roi_max) and a['num_lidar_pts']>0 else ignored).append(a)
        # Include confirmed coasting tracks; exclude tracks whose estimated XY leaves ROI.
        pred=[]
        for t in tracker.tracks:
            ego=inv[:2,:2]@t.x[:2]+inv[:2,3]+inv[:2,2]*f.T_world_ego[2,3]
            if t.confirmed and np.all(ego>=np.asarray(cfg.roi_min)[:2]) and np.all(ego<=np.asarray(cfg.roi_max)[:2]): pred.append(t)
        pp=[t.x[:2] for t in pred]; gg=[a['translation'][:2] for a in gt]; pairs=associate(pp,gg,gate); usedp={p for p,g in pairs}; usedg={g for p,g in pairs}
        # Ignore unmatched predictions near excluded GT, except duplicates near eligible GT.
        ign=0; ignored_pred=set()
        for p,t in enumerate(pred):
            if p in usedp: continue
            near=lambda aa:any(np.linalg.norm(t.x[:2]-np.asarray(a['translation'][:2]))<=gate for a in aa)
            if near(ignored) and not near(gt):
                ign+=1; ignored_pred.add(p)
        c.update(gt=len(gt),pred=len(pred)-ign,tp=len(pairs),fp=len(pred)-len(pairs)-ign,fn=len(gt)-len(pairs),ignored=ign)
        for j,a in enumerate(gt):
            if j not in usedg and a['instance_token'] in last: missed.add(a['instance_token'])
        for p,t in enumerate(pred):
            if p not in ignored_pred:
                for a in gt:
                    if np.linalg.norm(t.x[:2]-np.asarray(a['translation'][:2]))<=gate: counts[t.id,a['instance_token']]+=1
        for p,g in pairs:
            t=pred[p]; a=gt[g]; key=a['instance_token']
            if key in last and last[key]!=t.id: c['switches']+=1
            if key in missed: c['fragments']+=1; missed.remove(key)
            last[key]=t.id; v=reference_velocity(a,ds.tables); s=None if v is None else float(np.linalg.norm(v))
            rows.append(dict(scene=index,frame=i,timestamp=f.timestamp,track_id=t.id,instance_token=key,misses=t.misses,center_error=float(np.linalg.norm(t.x[:2]-np.asarray(a['translation'][:2]))),speed=t.speed,gt_speed=s,speed_error=None if s is None else t.speed-s,vx_error=None if v is None else float(t.x[2]-v[0]),vy_error=None if v is None else float(t.x[3]-v[1])))
    elapsed=time.perf_counter()-start
    c['idtp'],c['idfp'],c['idfn']=identity_counts(counts,c['pred'],c['gt'])
    return c,rows,times,elapsed


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,type=Path);p.add_argument('--scene',type=int);p.add_argument('--limit',type=int);p.add_argument('--gate',type=float,default=2.);p.add_argument('--output',type=Path,default=Path('output/tracking_eval'));a=p.parse_args()
    if a.gate<=0 or (a.limit is not None and a.limit<=0):p.error('positive gate and limit required')
    a.output.mkdir(parents=True,exist_ok=True); total=Counter(); rows=[]; times=[]; elapsed=0; scenes=[]
    for index in ([a.scene] if a.scene is not None else range(10)):
        c,r,t,e=run_scene(a.dataset,index,a.gate,a.limit); total.update(c);rows.extend(r);times.extend(t);elapsed+=e; s=summarize(c,r,t,e);scenes.append(dict(scene=index,**s));print(json.dumps(s),flush=True)
    result=dict(gate=a.gate,overall=summarize(total,rows,times,elapsed),scenes=scenes)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2));
    if rows:
        with (a.output/'matches.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(result['overall'],indent=2))

if __name__=='__main__': main()
