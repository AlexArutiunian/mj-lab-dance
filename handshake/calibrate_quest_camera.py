"""Estimate rigid Quest OpenXR -> D415 color-camera transform from a paired recording."""
import argparse
import json
from pathlib import Path
import numpy as np


def rigid_fit(source,target):
    a=source.mean(0);b=target.mean(0)
    u,s,vt=np.linalg.svd((source-a).T@(target-b))
    if s[1]<1e-5:raise ValueError('Calibration motion is degenerate: move hands in several directions')
    correction=np.eye(3);correction[2,2]=np.linalg.det(vt.T@u.T)
    rotation=vt.T@correction@u.T
    translation=b-rotation@a
    residual=np.linalg.norm(source@rotation.T+translation-target,axis=1)
    return rotation,translation,residual


def robust_fit(source,target,seed=42,threshold=.08):
    rng=np.random.default_rng(seed);best=np.zeros(len(source),bool)
    for _ in range(500):
        idx=rng.choice(len(source),3,replace=False)
        try:r,t,_=rigid_fit(source[idx],target[idx])
        except ValueError:continue
        mask=np.linalg.norm(source@r.T+t-target,axis=1)<threshold
        if mask.sum()>best.sum():best=mask
    if best.sum()<12:raise ValueError('Not enough consistent wrist observations')
    r,t,_=rigid_fit(source[best],target[best])
    return r,t,np.linalg.norm(source@r.T+t-target,axis=1),best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path)
    p.add_argument('--out',type=Path,default=Path('handshake_runs/quest_camera_calibration.json'))
    p.add_argument('--start-seconds',type=float,default=0.,help='exclude empty/invalid initial frames')
    p.add_argument('--end-seconds',type=float,default=float('inf'))
    args=p.parse_args()
    sources=[];targets=[];sample_times=[]
    with np.load(args.recording,allow_pickle=False) as data:
        fx,fy,cx,cy=data['intrinsics'];scale=float(data['depth_scale'])
        depths=data['depth_raw'];points=data['joints_2d'];quest=data['quest_values']
        elapsed=(data['timestamp_ns']-data['timestamp_ns'][0])/1e9
        eligible=data['quest_valid']&(elapsed>=args.start_seconds)&(elapsed<=args.end_seconds)
        for i in np.flatnonzero(eligible):
            depth=depths[i]
            for joint,start in [(62,13),(41,20)]:
                x,y=np.rint(points[i,joint]).astype(int)
                if not (2<=x<depth.shape[1]-2 and 2<=y<depth.shape[0]-2):continue
                patch=depth[y-2:y+3,x-2:x+3]*scale
                valid=patch[(patch>.3)&(patch<4.)]
                if len(valid)<12:continue
                z=float(np.median(valid))
                if np.std(valid)>.04:continue
                targets.append([(x-cx)*z/fx,(y-cy)*z/fy,z])
                sources.append(quest[i,start:start+3])
                sample_times.append(elapsed[i])
    if len(sources)<12:raise ValueError('Need at least 12 valid paired wrist observations')
    source=np.asarray(sources);target=np.asarray(targets)
    # Temporal block split avoids putting adjacent near-identical frames into
    # both training and validation. Outliers stay in validation statistics.
    train=(np.floor(sample_times).astype(int)%2)==0
    if train.sum()<12 or (~train).sum()<12:raise ValueError('Need more motion for held-out validation')
    r,t,train_error,inliers=robust_fit(source[train],target[train])
    validation=np.linalg.norm(source[~train]@r.T+t-target[~train],axis=1)
    validation_report=dict(train_inliers=int(inliers.sum()),train_total=int(train.sum()),
        validation_count=len(validation),validation_median_m=float(np.median(validation)),
        validation_p90_m=float(np.percentile(validation,90)),
        validation_within_8cm=float(np.mean(validation<.08)),recording=str(args.recording),
        start_seconds=args.start_seconds,end_seconds=args.end_seconds if np.isfinite(args.end_seconds) else None)
    print(json.dumps(validation_report,indent=2),flush=True)
    error=validation
    rms=float(np.sqrt(np.mean(error**2)))
    validation_report.update(validation_rms_m=rms,accepted=rms<=.08)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.with_suffix('.validation.json').write_text(json.dumps(validation_report,indent=2)+'\n')
    if rms>.08:raise ValueError(f'Calibration rejected: RMS={rms:.3f}m; check timing and occlusion')
    result=dict(rotation=r.tolist(),translation_m=t.tolist(),rms_m=rms,
        observations=len(sources),source='Quest OpenXR',target='D415 color camera',
        recording=str(args.recording),status='candidate; validate on held-out hand movements',
        limitations='Depth gives wrist surface, not joint center. Host arrival alignment only.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
