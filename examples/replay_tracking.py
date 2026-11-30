import argparse,csv,json,time
from pathlib import Path
from collections import defaultdict,deque
import numpy as np
import cv2
import open3d as o3d
from datasets.nuscenes_dataset import NuScenesDataset
from perception.lidar_detector import DetectorConfig,LidarObjectDetector
from fusion.transformations import transform_points
from evaluation.metrics import ground_truth,match,CATEGORIES
from tracking.tracker import Tracker
from examples.replay_lidar_detection import bev


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,type=Path);p.add_argument('--scene',type=int,default=0);p.add_argument('--limit',type=int);p.add_argument('--output',type=Path,default=Path('output/tracking'));p.add_argument('--no-video',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(4)
    ds=NuScenesDataset(a.dataset,a.scene);det=LidarObjectDetector(DetectorConfig(enable_truck_profile=True,dbscan_vertical_weight=.5));tracker=Tracker(); rows=[];frames=[];writer=None;history=defaultdict(lambda:deque(maxlen=40));start=time.perf_counter()
    try:
        for i in range(min(len(ds),a.limit if a.limit is not None else len(ds))):
            tick=time.perf_counter();f=ds[i];pts=transform_points(f.points[:,:3],f.T_ego_lidar);o3d.utility.random.seed(42);d=det.detect(pts)
            centers=np.asarray([b.center for b in d.boxes]).reshape(-1,3);world=transform_points(centers,f.T_world_ego);t0=time.perf_counter();assoc=tracker.update(f.timestamp,world[:,:2]);tracking_ms=(time.perf_counter()-t0)*1000
            gt=ground_truth(f,det.config)[0] if f.is_keyframe else [];pairs=dict(match(d.boxes,gt,2.)) if f.is_keyframe else {};inv=np.linalg.inv(f.T_world_ego)
            for j,t in assoc.items():
                history[t.id].append(np.r_[t.x[:2],world[j,2]])
                rows.append(dict(frame=i,timestamp=f.timestamp,track_id=t.id,confirmed=t.confirmed,hits=t.hits,x=t.x[0],y=t.x[1],vx=t.x[2],vy=t.x[3],speed_mps=t.speed,speed_mph=t.speed*2.236936,gt_matched=j in pairs if f.is_keyframe else ''))
            active={t.id for t in tracker.tracks};history={k:v for k,v in history.items() if k in active};history=defaultdict(lambda:deque(maxlen=40),history)
            if not a.no_video:
                image=bev(d.object_points,d.boxes,gt)
                for j,t in assoc.items():
                    if not t.confirmed: continue
                    trail=transform_points(np.array(history[t.id]),inv);pix=np.rint(np.column_stack((180-trail[:,1]*11,690-trail[:,0]*11))).astype(np.int32)
                    if len(pix)>1:cv2.polylines(image,[pix],False,(0,200,255),1)
                    x,y=pix[-1];cv2.putText(image,f'{t.id}: {t.speed*2.236936:.1f}',(int(x),int(y)),0,.4,(0,255,255),1)
                cv2.putText(image,f'Frame {i} | ID: mph',(5,15),0,.4,(255,255,255),1)
                if writer is None:
                    writer=cv2.VideoWriter(str(a.output/'tracking.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(360,720))
                    if not writer.isOpened():raise RuntimeError('Video writer failed')
                writer.write(image)
            frames.append(dict(frame=i,timestamp=f.timestamp,boxes=len(d.boxes),confirmed=sum(t.confirmed for t in assoc.values()),active=len(tracker.tracks),tracking_ms=tracking_ms,wall_ms=(time.perf_counter()-tick)*1000))
            if (i+1)%50==0:print('Processed',i+1,flush=True)
    finally:
        if writer is not None:writer.release()
    elapsed=time.perf_counter()-start
    if not frames:raise RuntimeError('No frames')
    for name,data in [('tracks',rows),('frames',frames)]:
        with (a.output/(name+'.csv')).open('w') as out:
            if data:
                w=csv.DictWriter(out,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary=dict(frames=len(frames),fps=len(frames)/elapsed,created_tracks=tracker.next_id-1,confirmed_ids=len({r['track_id'] for r in rows if r['confirmed']}),mean_tracking_ms=float(np.mean([r['tracking_ms'] for r in frames])),p95_tracking_ms=float(np.percentile([r['tracking_ms'] for r in frames],95)))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':main()
