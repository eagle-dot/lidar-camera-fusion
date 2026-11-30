"""Keyframe oracle fusion ablation; all sweeps update the unchanged tracker."""
import argparse,csv,json,time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from fusion.object_association import associate
from examples.evaluate_tracking import associate as match_centers


def corners(a):
    w,l,h=a['size']; q=a['rotation']; R=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()
    return np.array([[l,w,-h],[-l,w,-h],[-l,-w,-h],[l,-w,-h],[l,w,h],[-l,w,h],[-l,-w,h],[l,-w,h]])/2 @ R.T + a['translation']


CHANNELS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")

def run(root,index,gate,limit,output,video,camera_count=3, pace=0., capacity=4):
    import cv2,open3d as o3d
    from datasets.nuscenes_dataset import NuScenesDataset
    from datasets.nuscenes_camera_dataset import NuScenesCameraDataset
    from perception.lidar_detector import DetectorConfig,LidarObjectDetector
    from fusion.transformations import transform_points
    from fusion.box_projection import BoundingBoxProjector
    from tracking.tracker import Tracker
    from evaluation.metrics import CATEGORIES
    ds=NuScenesDataset(root,index)
    cams=[NuScenesCameraDataset(root,index,ch) for ch in CHANNELS[:camera_count]]
    keycams=[{r['sample_token']:i for i,r in enumerate(cam.frames) if r['is_key_frame']} for cam in cams]
    cfg=DetectorConfig(enable_truck_profile=True,dbscan_vertical_weight=.5); det=LidarObjectDetector(cfg); tracker=Tracker()
    totals=Counter(); rows=[]; writer=None; start=time.perf_counter(); times=[]; support={}
    def lidar_job(i):
        f=ds[i]; o3d.utility.random.seed(42)
        d=det.detect(transform_points(f.points[:,:3],f.T_ego_lidar))
        world=transform_points(np.asarray([b.center for b in d.boxes]).reshape(-1,3),f.T_world_ego)
        return f,d,world

    def camera_job(cam,ci):
        c=cam[ci]; image=c.image.copy(); h,w=image.shape[:2]
        return c,image,BoundingBoxProjector(c.intrinsic,w,h)

    count=min(len(ds),limit or len(ds)); pending=deque(); next_i=0
    origin=ds.records[0]['timestamp']*1e-6
    latencies=[]; lateness=[]
    def submit(i):
        stamp=ds.records[i]['timestamp']*1e-6
        due=start+(stamp-origin)/pace if pace else time.perf_counter()
        if pace: time.sleep(max(0.,due-time.perf_counter()))
        tick=time.perf_counter(); record=ds.records[i]; jobs=[]
        if record['is_key_frame']:
            for channel,cam,keys,pool in zip(CHANNELS,cams,keycams,camera_pools):
                ci=keys.get(record['sample_token'])
                if ci is not None and abs(cam.frames[ci]['timestamp']*1e-6-stamp)<=.05:
                    jobs.append((channel,pool.submit(camera_job,cam,ci)))
        pending.append((i,tick,due,lidar_pool.submit(lidar_job,i),jobs))
    lidar_pool=ThreadPoolExecutor(max_workers=1)
    camera_pools=[ThreadPoolExecutor(max_workers=1) for _ in cams]
    try:
        while next_i<count or pending:
            while next_i<count and len(pending)<capacity:
                if pace and pending and start+(ds.records[next_i]['timestamp']*1e-6-origin)/pace>time.perf_counter(): break
                submit(next_i); next_i+=1
            i,tick,due,lf,jobs=pending.popleft()
            f,d,world=lf.result()
            lateness.append(max(0.,tick-due)*1000)
            tracks=tracker.update(f.timestamp,world[:,:2]); totals['sweeps']+=1
            support={k:v for k,v in support.items() if k in {t.id for t in tracker.tracks}}
            if not f.is_keyframe: times.append((time.perf_counter()-tick)*1000); latencies.append((time.perf_counter()-due)*1000); continue
            token=ds.records[i]['sample_token']
            visible=set(); matched={}; oracle_ids=set(); matched_ids=set(); gt_map={}; ignored_map={}; front_visible=set(); front_gt=[]; front_ignored=[]; views=[]
            inv=np.linalg.inv(f.T_world_ego)
            totals['skipped_camera_views']+=camera_count-len(jobs)
            for channel,job in jobs:
                c,image,proj=job.result()
                T=np.linalg.inv(c.T_world_camera); lp=proj.project_boxes(d.boxes,T@f.T_world_ego)
                vis=[j for j,p in enumerate(lp) if p.valid]; oracle=[]; local_gt=[]; local_ignored=[]
                for a in f.annotations:
                    if not any(a['category_name']==k or a['category_name'].startswith(k+'.') for k in CATEGORIES): continue
                    p=proj.project_camera_corners(transform_points(corners(a),T))
                    if not p.valid: continue
                    oracle.append((a,p.bbox_xyxy)); aid=a['instance_token']; oracle_ids.add(aid)
                    ego=transform_points(np.asarray([a['translation']]),inv)[0]
                    eligible=np.all(ego>=cfg.roi_min) and np.all(ego<=cfg.roi_max) and a['num_lidar_pts']>0
                    (gt_map if eligible else ignored_map)[aid]=a
                    (local_gt if eligible else local_ignored).append(a)
                pairs=associate([lp[j].bbox_xyxy for j in vis],[b for a,b in oracle],gate)
                local={vis[j]:(oracle[k][0],v) for j,k,v in pairs}
                for j,(a,v) in local.items():
                    matched_ids.add(a['instance_token'])
                    if j not in matched or v>matched[j][1]: matched[j]=(a,v,channel)
                visible.update(vis)
                if channel=='CAM_FRONT': front_visible=set(vis); front_gt=local_gt; front_ignored=local_ignored
                views.append((channel,image,lp,vis,oracle,local,c.timestamp))
            if not views or views[0][0]!='CAM_FRONT':
                totals['skipped_keyframes']+=1; times.append((time.perf_counter()-tick)*1000); latencies.append((time.perf_counter()-due)*1000); continue
            totals.update(keyframes=1,visible_lidar=len(visible),oracle=len(oracle_ids),associated=len(matched),camera_only=len(oracle_ids-matched_ids))
            cstamp=views[0][-1]
            for j,t in tracks.items():
                status='confirmed' if j in matched else 'unconfirmed' if j in visible else 'unobserved'
                if j in matched:
                    a,v,channel=matched[j]; support[t.id]=(a['category_name'],f.timestamp)
                label,stamp=support.get(t.id,('',None))
                rows.append(dict(scene=index,frame=i,track_id=t.id,status=status,track_confirmed=t.confirmed,category=label,category_age_s=None if stamp is None else f.timestamp-stamp,iou=matched[j][1] if j in matched else None,speed_mps=t.speed,offset_ms=(cstamp-f.timestamp)*1000, camera=matched[j][2] if j in matched else ""))
            for name,indices,gt,ignored in [('F0',sorted(visible),list(gt_map.values()),list(ignored_map.values())),('F1',sorted(matched),list(gt_map.values()),list(ignored_map.values())),('F2',sorted(visible),list(gt_map.values()),list(ignored_map.values())),('front_F0',sorted(front_visible),front_gt,front_ignored),('front_F1',sorted(front_visible & matched.keys()),front_gt,front_ignored)]:
                p=world[indices,:2]; g=[a['translation'][:2] for a in gt]; m=match_centers(p,g,2.); used={j for j,k in m}; ign=0
                for j,x in enumerate(p):
                    if j not in used and any(np.linalg.norm(x-np.asarray(a['translation'][:2]))<=2 for a in ignored) and not any(np.linalg.norm(x-np.asarray(a['translation'][:2]))<=2 for a in gt): ign+=1
                totals.update({name+'_tp':len(m),name+'_fp':len(p)-len(m)-ign,name+'_fn':len(gt)-len(m),name+'_ignored':ign})
            if video:
                tiles=[]
                for channel,image,lp,vis,oracle,local,stamp in views:
                    for a,b in oracle:
                        x,y,u,v=np.rint(b).astype(int); cv2.rectangle(image,(x,y),(u,v),(255,255,0),2)
                    for j in vis:
                        x,y,u,v=np.rint(lp[j].bbox_xyxy).astype(int); color=(0,255,0) if j in local else (0,165,255); cv2.rectangle(image,(x,y),(u,v),color,2)
                    cv2.putText(image,channel,(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
                    tiles.append(cv2.resize(image,(640,360)))
                while len(tiles)<camera_count: tiles.append(np.zeros_like(tiles[0]))
                if camera_count==6: image=np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])])
                else: image=np.hstack(tiles)
                h,w=image.shape[:2]
                if writer is None:
                    writer=cv2.VideoWriter(str(output/f'scene_{index}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),2.,(w,h))
                    if not writer.isOpened(): raise RuntimeError('Video writer failed')
                writer.write(image)
            times.append((time.perf_counter()-tick)*1000)
            latencies.append((time.perf_counter()-due)*1000)
    finally:
        lidar_pool.shutdown(wait=True)
        for pool in camera_pools: pool.shutdown(wait=True)
        if writer is not None: writer.release()
    totals['elapsed_s']=time.perf_counter()-start
    return totals,rows,times,latencies,lateness


def summary(c):
    r=dict(c)
    for n in ('F0','F1','F2','front_F0','front_F1'):
        t,p,f=(c[n+'_'+k] for k in ('tp','fp','fn'))
        r[n]=dict(precision=t/(t+p) if t+p else None,recall=t/(t+f) if t+f else None,f1=2*t/(2*t+p+f) if 2*t+p+f else None)
    r['fps']=c['sweeps']/c['elapsed_s']; return r


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--scene',type=int); p.add_argument('--limit',type=int); p.add_argument('--iou',type=float,default=.3); p.add_argument('--output',type=Path,required=True); p.add_argument('--video',action='store_true'); p.add_argument('--cameras',type=int,choices=[1,3,6],default=3); p.add_argument('--pace',type=float,default=0.); p.add_argument('--capacity',type=int,default=4); a=p.parse_args()
    if a.capacity<1 or a.pace<0 or not np.isfinite(a.pace) or not 0<a.iou<=1 or (a.limit is not None and a.limit<=0): p.error('Invalid gate or limit')
    a.output.mkdir(parents=True,exist_ok=True); total=Counter(); rows=[]; times=[]; scenes=[]; latencies=[]; lateness=[]
    for i in ([a.scene] if a.scene is not None else range(10)):
        c,r,t,l,q=run(a.dataset,i,a.iou,a.limit,a.output,a.video,a.cameras,a.pace,a.capacity); latencies.extend(l); lateness.extend(q); total.update(c); rows.extend(r); times.extend(t); scenes.append(dict(scene=i,**summary(c))); print(json.dumps(scenes[-1]),flush=True)
    result=dict(pace=a.pace,capacity=a.capacity,scheduled_latency_p95_ms=float(np.percentile(latencies,95)),scheduled_latency_mean_ms=float(np.mean(latencies)),submission_lateness_p95_ms=float(np.percentile(lateness,95)),deadline_misses_50ms=int(np.sum(np.asarray(latencies)>50)),camera_count=a.cameras,iou_gate=a.iou,overall=summary(total),scenes=scenes,mean_ms=float(np.mean(times)),p95_ms=float(np.percentile(times,95)))
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
    if rows:
        with (a.output/'associations.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

if __name__=='__main__': main()
