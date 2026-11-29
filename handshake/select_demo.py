"""Select a demonstration interval; selection is not whole-recording validation."""
import argparse,json
from pathlib import Path
import numpy as np
from .calibrate_quest_camera import robust_fit


def main():
    p=argparse.ArgumentParser();p.add_argument('recording',type=Path)
    p.add_argument('--out',type=Path,default=Path('handshake_runs/selected_demo'))
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.recording) as d:
        t=(d['timestamp_ns']-d['timestamp_ns'][0])/1e9;v=d['quest_valid'];q=d['quest_values']
        points=d['joints_2d'];depths=d['depth_raw'];joints=d['joints_camera_m']
        fx,fy,cx,cy=d['intrinsics'];scale=float(d['depth_scale'])
        camera=np.full((len(t),2,3),np.nan)
        for i in np.flatnonzero(v):
            for side,joint in enumerate([62,41]):
                x,y=np.rint(points[i,joint]).astype(int)
                if not(2<=x<638 and 2<=y<478):continue
                z=depths[i,y-2:y+3,x-2:x+3]*scale;z=z[(z>.3)&(z<4)]
                if len(z)<12 or z.std()>.04:continue
                z=np.median(z);camera[i,side]=[(x-cx)*z/fx,(y-cy)*z/fy,z]
        results=[]
        for start in np.arange(6,max(6,t[-1]-10),1):
            end=start+8;mask=(t>=start)&(t<end)
            if v[mask].mean()<.8:continue
            source=np.stack([q[:,13:16],q[:,20:23]],axis=1)
            ok=mask[:,None]&v[:,None]&np.isfinite(camera).all(2)
            aa=source[ok];bb=camera[ok];times=np.broadcast_to(t[:,None],ok.shape)[ok]
            train=np.floor(times).astype(int)%2==0
            if min(train.sum(),(~train).sum())<20:continue
            try:r,tr,_,inside=robust_fit(aa[train],bb[train])
            except ValueError:continue
            err=np.linalg.norm(aa[~train]@r.T+tr-bb[~train],axis=1)
            results.append(dict(start=float(start),end=float(end),coverage=float(v[mask].mean()),
                median_m=float(np.median(err)),p90_m=float(np.percentile(err,90)),
                within8cm=float(np.mean(err<.08)),rotation=r.tolist(),translation_m=tr.tolist()))
        if not results:raise ValueError('No 8s interior interval with >=80% Quest coverage')
        results.sort(key=lambda x:(x['p90_m'],x['median_m']))
        selected=results[0];mask=(t>=selected['start'])&(t<selected['end'])
        np.savez_compressed(args.out/'motion.npz',time_s=t[mask],joints_camera_m=joints[mask],
            quest_values=q[mask],quest_valid=v[mask],rotation=selected['rotation'],
            translation_m=selected['translation_m'])
        report=dict(source=str(args.recording),selected=selected,candidates=results,
                    limitation='Best interior interval selected for demonstration, not an unbiased evaluation')
        (args.out/'selection.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(selected,indent=2),flush=True)


if __name__=='__main__':main()
