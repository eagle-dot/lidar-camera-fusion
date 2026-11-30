import argparse,csv,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
import open3d as o3d
from datasets.nuscenes_dataset import NuScenesDataset
from perception.lidar_detector import DetectorConfig,LidarObjectDetector
from perception.cluster_merger import merge_clusters
from examples.diagnose_lidar_detection import analyze_clusters
from fusion.transformations import transform_points
from evaluation.metrics import ground_truth,match,errors

class NoProjection:
    def project_box(self,*args): return None

def band(b):
    return str(np.searchsorted([10,20,40,60],np.linalg.norm(b.center[:2]),side='right'))

def write(path,rows):
    if not rows:
        path.write_text('')
    else:
        with path.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,type=Path);p.add_argument('--scene',type=int);p.add_argument('--limit',type=int);p.add_argument('--output',type=Path,default=Path('output/evaluation'));a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(4)
    configs=[(False,1.,False),(True,1.,False),(True,.5,False),(True,.5,True)]
    detectors=[LidarObjectDetector(DetectorConfig(enable_truck_profile=t,dbscan_vertical_weight=w,dbscan_adaptive=d)) for t,w,d in configs]
    totals=defaultdict(lambda:np.zeros(3,dtype=int)); frames=[]; pairs=[]; partial=[]
    scenes=[a.scene] if a.scene is not None else range(len(NuScenesDataset(a.dataset,0).scenes))
    for s in scenes:
        ds=NuScenesDataset(a.dataset,s); indices=[i for i,r in enumerate(ds.records) if r['is_key_frame']][:a.limit]
        for i in indices:
            f=ds[i];pts=transform_points(f.points[:,:3],f.T_ego_lidar);gt,ignored=ground_truth(f,detectors[0].config)
            results=[]
            for k,det in enumerate(detectors):
                o3d.utility.random.seed(42);start=time.perf_counter();d=det.detect(pts);ms=(time.perf_counter()-start)*1000
                results.append((list(d.boxes),[],ms,d.ground_valid))
                if k==3:
                    start=time.perf_counter();r=analyze_clusters(d,det,NoProjection(),None) if d.ground_valid else []
                    extra=(time.perf_counter()-start)*1000
                    part=[x['box'] for x in r if x['partial_candidate']];start=time.perf_counter();merged,audit=merge_clusters(r,det.get_vehicle_profiles());merge_ms=(time.perf_counter()-start)*1000
                    results[-1]=(list(d.boxes),part,ms+extra,d.ground_valid)
                    results.append(([x['box'] for x in merged if x['accepted']],part,ms+extra+merge_ms,d.ground_valid))
            for k,(pred,part,ms,valid) in enumerate(results):
                for gate in (.5,1.,2.,4.):
                    m=match(pred,gt,gate); pi={x for x,y in m};gi={y for x,y in m}
                    # Ignore unmatched predictions near excluded vehicle annotations only.
                    fp=[x for x,b in enumerate(pred) if x not in pi and (any(np.linalg.norm(b.center[:2]-g.center[:2])<=gate for g in gt) or not any(np.linalg.norm(b.center[:2]-g.center[:2])<=gate for g in ignored))]
                    fn=[y for y in range(len(gt)) if y not in gi]
                    counts=[len(m),len(fp),len(fn)];totals[k,gate,'all']+=counts
                    for x,y in m: totals[k,gate,band(gt[y])][0]+=1
                    for x in fp: totals[k,gate,band(pred[x])][1]+=1
                    for y in fn: totals[k,gate,band(gt[y])][2]+=1
                    frames.append(dict(scene=s,frame=i,experiment=k,gate=gate,tp=counts[0],fp=counts[1],fn=counts[2],ignored_predictions=len(pred)-len(pi)-len(fp),gt=len(gt),ignored_gt=len(ignored),ground_valid=valid,processing_ms=ms))
                    for x,y in m: pairs.append(dict(scene=s,frame=i,experiment=k,gate=gate,**errors(pred[x],gt[y])))
                    # Surface recovery: fraction of missed GT with a partial center inside its upright box (+0.3m).
                    if k>=3:
                        hits=set()
                        for b in part:
                            candidates=[]
                            for y in fn:
                                g=gt[y];local=(b.center-g.center)@g.rotation_matrix()
                                if np.all(np.abs(local)<=g.dimensions/2+.3): candidates.append((np.linalg.norm(local),y))
                            if candidates: hits.add(min(candidates)[1])
                        partial.append(dict(scene=s,frame=i,experiment=k,gate=gate,candidates=len(part),missed_gt=len(fn),recovered=len(hits)))
        print(ds.scene['name'],len(indices),'keyframes complete',flush=True)
    summary=[]
    for (k,g,b),(tp,fp,fn) in sorted(totals.items()):
        summary.append(dict(experiment=k,gate=g,band=b,tp=int(tp),fp=int(fp),fn=int(fn),precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None))
    geometry=[]
    for k in range(5):
        for gate in (.5,1.,2.,4.):
            rr=[r for r in pairs if r['experiment']==k and r['gate']==gate]
            ff=[r['processing_ms'] for r in frames if r['experiment']==k and r['gate']==gate]
            pp=[r for r in partial if r['experiment']==k and r['gate']==gate]
            row=dict(experiment=k,gate=gate,matches=len(rr),mean_ms=float(np.mean(ff)) if ff else None,p95_ms=float(np.percentile(ff,95)) if ff else None,partial_candidates=sum(r['candidates'] for r in pp),partial_recovered=sum(r['recovered'] for r in pp),partial_missed_gt=sum(r['missed_gt'] for r in pp))
            for metric in ('center_xy','center_3d','length','width','height','yaw_deg','bev_iou','iou_3d'):row['mean_'+metric]=float(np.mean([r[metric] for r in rr])) if rr else None
            geometry.append(row)
    for name,rows in [('geometry',geometry),('summary',summary),('frames',frames),('matches',pairs),('partial',partial)]:write(a.output/(name+'.csv'),rows)
    for r in summary:
        if r['band']=='all' and r['gate']==2:print(r)

if __name__=='__main__':main()
