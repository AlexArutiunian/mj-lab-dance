"""Evaluate alternative general controllers on the same local recorded targets."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .physical_live import ReferenceBuffer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['sonic','twist2','protomotions'],required=True)
    args=p.parse_args()
    if args.backend=='sonic':
        from .sonic_tracker import SonicTracker
        tracker=SonicTracker()
    elif args.backend=='twist2':
        from .twist_tracker import TwistTracker
        tracker=TwistTracker()
    else:
        from .physical_live import GeneralTracker
        tracker=GeneralTracker(Path('/home/al/Github/ProtoMotions'))
        tracker.default=np.asarray(tracker.contract.control.pd_action_offset)
    q=np.r_[[0,0,.78,1,0,0,0],tracker.default]
    if args.backend=='twist2':q[2]=.793
    buffer=ReferenceBuffer();buffer.add(0,q);buffer.add(20,q)
    for t in np.arange(0,5,tracker.dt):tracker.step(buffer,float(t))
    print('Nominal hold:',{'height':float(tracker.data.qpos[2]),'fallen':tracker.fallen},flush=True)
    if tracker.fallen:raise RuntimeError('Nominal hold failed: validate the host/model before ranking this policy')
    root=Path('handshake_runs/physical_tracking')
    for name in ['record1','record2']:
        with np.load(root/name/'rollout.npz') as d:ref=d['reference_qpos'];ts=d['time_s']
        buffer=ReferenceBuffer();tracker.ready=False;tracker.frames=0
        actual=[];errors=[];fall_count=0;first_fall=None;add=0
        horizon=max(tracker.steps)*tracker.dt;extended=False
        times=np.arange(0,ts[-1]+1e-8,tracker.dt)
        for t in times:
            while add<len(ts) and ts[add]<=t+horizon+.05:
                buffer.add(float(ts[add]),ref[add]);add+=1
            if add==len(ts) and not extended:
                buffer.add(float(ts[-1]+1),ref[-1]);extended=True
            if not tracker.ready:tracker.reset(buffer.at(t)[0])
            # Measure before advancing physics: state and reference have the same time.
            actual.append(tracker.data.qpos.copy())
            errors.append(abs(actual[-1][7:]-buffer.at(t)[0][7:]))
            tracker.step(buffer,float(t))
            fall_count+=tracker.fallen
            if tracker.fallen and first_fall is None:first_fall=float(t)
        report={'backend':args.backend,'clip':name,'frames':len(actual),'dt':tracker.dt,
                'finite':bool(np.isfinite(actual).all()),'fall_frames':fall_count,'first_fall_s':first_fall,
                'joint_mae_rad':float(np.mean(errors)),
                'root_xy_drift_m':float(np.linalg.norm(np.asarray(actual)[-1,:2]-np.asarray(actual)[0,:2])),
                'inference_median_ms':float(np.median(tracker.timings)),
                'reference_sha256':hashlib.sha256((root/name/'rollout.npz').read_bytes()).hexdigest(),
                'protocol':'Same full reference interval, pre-step state at matching reference timestamp; final pose held for lookahead only.',
                'limitation':'Experimental Python host; no equivalence claim with native deployment. Fixed original anchored-root reference.'}
        out=root/(name+'_'+args.backend+'_matched');out.mkdir(exist_ok=True)
        np.savez_compressed(out/'rollout.npz',time_s=times,actual_qpos=actual)
        (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)


if __name__=='__main__':main()
