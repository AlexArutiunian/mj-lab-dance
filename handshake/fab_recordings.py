"""Measure FAB-L on local RGB-D recordings without changing the live capture.

Run in the isolated fab-l environment. This first comparison uses the supported
MHR keypoints and G1-head mode, without the optional licensed SMPL body fit.
"""
import argparse,json,time,hashlib,subprocess
from pathlib import Path
import numpy as np
import cv2
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=float,default=0);p.add_argument('--end',type=float,default=float('inf'))
    p.add_argument('--stride',type=int,default=1);p.add_argument('--limit',type=int,default=0)
    p.add_argument('--fast',action='store_true');p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--boxes',choices=['detect','recorded'],default='detect')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.stride<1:raise ValueError('stride must be positive')
    with np.load(args.source) as data:
        timestamp=data['timestamp_ns'];times=(timestamp-timestamp[0])/1e9
        ids=np.flatnonzero((times>=args.start)&(times<=args.end))[::args.stride]
        if args.limit and len(ids)>args.limit:ids=ids[np.linspace(0,len(ids)-1,args.limit).astype(int)]
        if not len(ids):raise ValueError('Empty source interval')
        images=data['rgb_bgr'][ids]
        boxes=data['person_roi'][ids] if args.boxes=='recorded' else None
        fx,fy,cx,cy=data['intrinsics'];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],np.float32)
    from fab import paths
    from fab.predictor import FABPredictor
    print('Loading FAB-L; fast='+str(args.fast),flush=True)
    model=FABPredictor('fab-l',fast=args.fast,smpl_fitter='',parts=False,mask=False,
                       bm_dir=str(args.out/'unused_smpl_models'),detector='deployed' if boxes is None else '')
    def predict(index):
        rgb=cv2.cvtColor(images[index],cv2.COLOR_BGR2RGB)
        return model.predict(rgb,K=K,boxes=None if boxes is None else boxes[index:index+1])
    for _ in range(args.warmup):predict(0)
    torch.cuda.synchronize();rows=[];timings=[];missing=[]
    for i,source_index in enumerate(ids):
        torch.cuda.synchronize();tick=time.perf_counter();people=predict(i);torch.cuda.synchronize()
        timings.append(1000*(time.perf_counter()-tick))
        if not people:missing.append(int(source_index));continue
        person=max(people,key=lambda person:float(np.prod(np.asarray(person['box'])[2:]-np.asarray(person['box'])[:2])))
        xyz=np.asarray(person['keypoints3d']);uv=np.asarray(person['keypoints2d_projected'])
        if xyz.shape!=(70,3) or not np.isfinite(xyz).all():raise ValueError('Invalid FAB skeleton')
        rows.append((int(source_index),xyz,uv,np.asarray(person.get('g1_q',np.full(29,np.nan))),
                     np.asarray(person.get('g1_root',np.full((3,3),np.nan)))))
        if len(rows)%10==0:print(f'{i+1}/{len(ids)} median={np.median(timings):.1f}ms',flush=True)
    if not rows:raise RuntimeError('FAB detected no people')
    indices=np.array([row[0] for row in rows])
    np.savez_compressed(args.out/'fab_motion.npz',source_indices=indices,source_time_s=times[indices],
        timestamp_ns=timestamp[indices],joints_camera_m=[row[1] for row in rows],joints_2d=[row[2] for row in rows],
        g1_q=[row[3] for row in rows],g1_root=[row[4] for row in rows],intrinsics=K)
    weight=paths.model_file('fab-l')
    report=dict(source=str(args.source.resolve()),frames_requested=len(ids),frames_detected=len(rows),missing_source_indices=missing,
                model='FAB-L',fast=args.fast,smpl_fit=False,boxes=args.boxes,backend=getattr(model,'backend',None),
                timing_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95))),
                median_fps=float(1000/np.median(timings)),gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                fab_commit=subprocess.check_output(['git','-C','/home/al/Github/FAB','rev-parse','HEAD'],text=True).strip(),
                model_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
                limitations='Recorded frames, not live end-to-end VR. MHR skeleton/G1-head mode; excludes optional SMPL fit. Warm-up excluded.')
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
