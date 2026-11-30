"""Keyframe oracle fusion ablation; all sweeps update the unchanged tracker."""
import argparse,csv,json,time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from threading import Thread, Condition
from copy import deepcopy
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

class FrameQueue:
    def __init__(self, capacity, drop=False):
        self.capacity=capacity; self.drop=drop; self.items=deque(); self.cv=Condition(); self.closed=False; self.dropped=[]; self.max_depth=0
    def put(self, item):
        with self.cv:
            while len(self.items)>=self.capacity and not self.closed:
                if self.drop:
                    self.dropped.append(self.items.popleft()[0]); break
                self.cv.wait()
            if self.closed: return
            self.items.append(item); self.max_depth=max(self.max_depth,len(self.items)); self.cv.notify_all()
    def get(self):
        with self.cv:
            while not self.items and not self.closed: self.cv.wait()
            if not self.items: return None
            item=self.items.popleft(); self.cv.notify_all(); return item
    def close(self):
        with self.cv: self.closed=True; self.cv.notify_all()


def run(root,index,gate,limit,output,video,camera_count=3,pace=0.,capacity=2,policy='block'):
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
    totals=Counter(); rows=[]; writer=None;  times=[]; support={}
    def lidar_job(i):
        f=ds[i]; o3d.utility.random.seed(42)
        d=det.detect(transform_points(f.points[:,:3],f.T_ego_lidar))
        world=transform_points(np.asarray([b.center for b in d.boxes]).reshape(-1,3),f.T_world_ego)
        return f,d,world

    def camera_job(cam,ci):
        c=cam[ci]; image=c.image.copy(); h,w=image.shape[:2]
        return c,image,BoundingBoxProjector(c.intrinsic,w,h)

    if video: raise ValueError('Video disabled for this benchmark')
    count=min(len(ds),limit or len(ds)); origin=ds.records[0]['timestamp']*1e-6
    input_q=FrameQueue(capacity,policy=='drop-oldest'); fusion_q=FrameQueue(capacity,policy=='drop-oldest')
    errors=[]; timings=[]; fusion_times=[]; camera_pools=[ThreadPoolExecutor(max_workers=1) for _ in cams]
    start=time.perf_counter()
    def produce():
        try:
            for i in range(count):
                due=start+(ds.records[i]['timestamp']*1e-6-origin)/pace if pace else time.perf_counter()
                if pace: time.sleep(max(0.,due-time.perf_counter()))
                input_q.put((i,due,time.perf_counter()))
        except BaseException as e: errors.append(e)
        finally: input_q.close()
    def fuse(item):
        nonlocal writer
        i,due,f,d,world,tracks,live_ids=item
        support_keys=list(support)
        for k in support_keys:
            if k not in live_ids: support.pop(k,None)
        jobs=[]; stamp=f.timestamp
        for channel,cam,keys,pool in zip(CHANNELS,cams,keycams,camera_pools):
            ci=keys.get(ds.records[i]['sample_token'])
            if ci is not None and abs(cam.frames[ci]['timestamp']*1e-6-stamp)<=.05:
                jobs.append((channel,pool.submit(camera_job,cam,ci)))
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
            totals['skipped_keyframes']+=1; return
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

    def fusion_worker():
        try:
            while True:
                item=fusion_q.get()
                if item is None: break
                t=time.perf_counter(); fuse(item); end=time.perf_counter()
                fusion_times.append(dict(frame=item[0],service_ms=(end-t)*1000,latency_ms=(end-item[1])*1000))
        except BaseException as e:
            errors.append(e); fusion_q.close(); input_q.close()
    producer=Thread(target=produce); worker=Thread(target=fusion_worker)
    producer.start(); worker.start()
    try:
        while True:
            item=input_q.get()
            if item is None: break
            i,due,submitted=item; t=time.perf_counter(); f,d,world=lidar_job(i); detected=time.perf_counter()
            tracks=tracker.update(f.timestamp,world[:,:2]); done=time.perf_counter()
            timings.append(dict(frame=i,keyframe=f.is_keyframe,queue_ms=(t-submitted)*1000,detection_ms=(detected-t)*1000,tracking_ms=(done-detected)*1000,latency_ms=(done-due)*1000))
            if f.is_keyframe:
                fusion_q.put((i,due,f,d,world,deepcopy(tracks),{t.id for t in tracker.tracks}))
    finally:
        input_q.close(); fusion_q.close(); producer.join(); worker.join()
        for pool in camera_pools: pool.shutdown(wait=True)
    if errors: raise RuntimeError('Worker failed') from errors[0]
    totals['sweeps']=len(timings); totals['input_frames']=count; totals['dropped_lidar']=len(input_q.dropped); totals['dropped_fusion']=len(fusion_q.dropped)
    totals['expected_keyframes']=sum(bool(r['is_key_frame']) for r in ds.records[:count]); totals['elapsed_s']=time.perf_counter()-start
    totals['max_input_depth']=input_q.max_depth; totals['max_fusion_depth']=fusion_q.max_depth
    return totals,rows,timings,fusion_times

def summary(c):
    r=dict(c)
    for n in ('F0','F1','F2','front_F0','front_F1'):
        t,p,f=(c[n+'_'+k] for k in ('tp','fp','fn'))
        r[n]=dict(precision=t/(t+p) if t+p else None,recall=t/(t+f) if t+f else None,f1=2*t/(2*t+p+f) if 2*t+p+f else None)
    r['fps']=c['sweeps']/c['elapsed_s']; return r


def stats(values):
    return dict(mean=float(np.mean(values)),p95=float(np.percentile(values,95)),maximum=float(np.max(values))) if values else None


def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--scene',type=int); p.add_argument('--limit',type=int); p.add_argument('--iou',type=float,default=.3); p.add_argument('--output',type=Path,required=True); p.add_argument('--cameras',type=int,choices=[1,3,6],default=3); p.add_argument('--pace',type=float,default=0.); p.add_argument('--capacity',type=int,default=2); p.add_argument('--policy',choices=['block','drop-oldest'],default='block'); a=p.parse_args()
    if a.capacity<1 or not np.isfinite(a.pace) or a.pace<0 or not 0<a.iou<=1 or (a.limit is not None and a.limit<=0) or (a.policy=='drop-oldest' and a.pace==0): p.error('Invalid parameters; drop-oldest requires pacing')
    a.output.mkdir(parents=True,exist_ok=True); total=Counter(); rows=[]; timings=[]; fusion=[]; scenes=[]
    for i in ([a.scene] if a.scene is not None else range(10)):
        c,r,t,f=run(a.dataset,i,a.iou,a.limit,a.output,False,a.cameras,a.pace,a.capacity,a.policy); total.update(c); rows.extend(r); timings.extend(dict(scene=i,**x) for x in t); fusion.extend(dict(scene=i,**x) for x in f); scenes.append(dict(scene=i,**summary(c))); print(json.dumps(scenes[-1]),flush=True)
    for k in ('max_input_depth','max_fusion_depth'): total[k]=max(s[k] for s in scenes)
    result=dict(pace=a.pace,policy=a.policy,capacity=a.capacity,camera_count=a.cameras,overall=summary(total),scenes=scenes,lidar={k:stats([x[k] for x in timings]) for k in ('queue_ms','detection_ms','tracking_ms','latency_ms')},fusion={k:stats([x[k] for x in fusion]) for k in ('service_ms','latency_ms')},deadline_misses_50ms=sum(x['latency_ms']>50 for x in timings),evaluated_keyframes_only=True)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
    for name,data in [('associations',rows),('lidar_timings',timings),('fusion_timings',fusion)]:
        if data:
            with (a.output/(name+'.csv')).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

if __name__=='__main__': main()
