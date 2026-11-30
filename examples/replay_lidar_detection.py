import argparse,csv,time,json
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
from examples.demo_object_projection import (NuScenesDataset,NuScenesCameraDataset,DetectorConfig,LidarObjectDetector,find_nearest,process_frame,draw_text,BoundingBoxProjector,BoxOverlay)
from evaluation.metrics import ground_truth


def bev(points,pred,gt):
    image=np.zeros((720,360,3),np.uint8)
    def pixels(p):
        return np.rint(np.column_stack((180-p[:,1]*11,690-p[:,0]*11))).astype(np.int32)
    for x in range(0,61,10):
        y=690-x*11
        cv2.line(image,(15,y),(345,y),(55,55,55),1)
        cv2.putText(image,str(x),(4,y),0,.4,(180,180,180),1)
    p=pixels(points[:,:2]); valid=(p[:,0]>=0)&(p[:,0]<360)&(p[:,1]>=0)&(p[:,1]<720);p=p[valid]
    image[p[:,1],p[:,0]]=(130,130,130)
    for boxes,color in [(gt,(255,180,0)),(pred,(0,255,0))]:
        for b in boxes: cv2.polylines(image,[pixels(b.corners()[:4,:2])],True,color,2)
    return image


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,type=Path);p.add_argument('--scene',type=int,default=0);p.add_argument('--camera',default='CAM_FRONT');p.add_argument('--output',type=Path,default=Path('output/replay'));p.add_argument('--limit',type=int);p.add_argument('--no-video',action='store_true');p.add_argument('--fps',type=float,default=12);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(4)
    ds=NuScenesDataset(a.dataset,a.scene); cams=NuScenesCameraDataset(a.dataset,a.scene,a.camera)
    ts=np.array([r['timestamp'] for r in ds.records])/1e6
    if not len(ts): raise ValueError('No LiDAR frames')
    det=LidarObjectDetector(DetectorConfig(enable_truck_profile=True,dbscan_vertical_weight=.5,dbscan_adaptive=False))
    rows=[];skipped=0;writer=None;start=time.perf_counter()
    try:
        for i in range(min(len(cams),a.limit if a.limit is not None else len(cams))):
            t=time.perf_counter();c=cams[i];j=find_nearest(ts,c.timestamp);offset=(ts[j]-c.timestamp)*1000
            if abs(offset)>50: skipped+=1;continue
            l=ds[j];load=(time.perf_counter()-t)*1000;o3d.utility.random.seed(42)
            r=process_frame(l,c,det);t2=time.perf_counter();d=r['detection'];gt=[];image=r['combined_image']
            if l.is_keyframe:
                gt,_=ground_truth(l,det.config);h,w=image.shape[:2];projector=BoundingBoxProjector(c.intrinsic,w,h)
                T=projector.ego_to_camera_transform(c.T_ego_camera,l.T_world_ego,c.T_world_ego)
                image=BoxOverlay(color=(255,180,0),draw_2d=False,draw_labels=False).draw(image,gt,projector.project_boxes(gt,T))
            panel=cv2.resize(image,(1280,720));draw_text(panel,[f'Camera {i} | LiDAR {j} | offset {offset:.1f} ms',f'E2 | green: prediction | cyan: GT {len(gt) if l.is_keyframe else "not annotated"}'])
            panel=np.hstack((panel,bev(d.object_points,d.boxes,gt)));extra=(time.perf_counter()-t2)*1000
            t3=time.perf_counter()
            if not a.no_video:
                if writer is None:
                    writer=cv2.VideoWriter(str(a.output/'replay.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),a.fps,(1640,720))
                    if not writer.isOpened(): raise RuntimeError('Video writer failed')
                writer.write(panel)
            if not rows:
                if not cv2.imwrite(str(a.output/'first_frame.jpg'),panel): raise RuntimeError('Image write failed')
            rows.append(dict(camera=i,lidar=j,offset_ms=offset,keyframe=l.is_keyframe,gt=len(gt),boxes=len(d.boxes),visible=r['visible_boxes'],load_ms=load,**r['timings'],extra_ms=extra,write_ms=(time.perf_counter()-t3)*1000,wall_ms=(time.perf_counter()-t)*1000))
            if len(rows)%25==0: print('Processed',len(rows),flush=True)
    finally:
        if writer is not None:writer.release()
    elapsed=time.perf_counter()-start
    if not rows:raise RuntimeError('No synchronized frames')
    with (a.output/'frames.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(frames=len(rows),skipped=skipped,wall_seconds=elapsed,fps=len(rows)/elapsed)
    for k in rows[0]:
        if k.endswith('_ms'):
            v=[r[k] for r in rows];summary[k]=dict(mean=float(np.mean(v)),p95=float(np.percentile(v,95)),max=float(np.max(v)))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
