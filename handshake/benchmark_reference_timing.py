"""Compare reference clocks with deterministic simulated camera packet arrivals."""
import argparse,json
from pathlib import Path
import numpy as np
from .physical_live import ReferenceBuffer,ReferenceClock
from .sonic_tracker import SonicTracker


class PreviousClock:
    def __init__(self):self.time=None
    def choose(self,deadline,oldest,newest):
        target=min(deadline-.25,newest-.18-1e-6)
        if target<oldest:return None
        if self.time is not None:target=max(self.time,min(target,self.time+.022))
        if target>newest-.18-1e-6:return None
        self.time=target
        return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-fps',type=float,default=10.)
    args=parser.parse_args()
    if not 1<=args.input_fps<=50:parser.error('input FPS must be between 1 and 50')
    root=Path('handshake_runs/physical_tracking');reports=[]
    for clip in ['record1','record2']:
        with np.load(root/clip/'rollout.npz') as d:
            poses=d['reference_qpos'];times=d['time_s']
        stride=max(1,round(1/(args.input_fps*np.median(np.diff(times)))))
        poses=poses[::stride];times=times[::stride]
        arrivals=times+.15+.02*np.sin(3*times)
        for label,clock in [('previous',PreviousClock()),('reserve',ReferenceClock(.25,.02,.18,reserve_ticks=2))]:
            tracker=SonicTracker();buffer=ReferenceBuffer();index=0;previous=None
            holds=0;velocities=[];errors=[];delays=[];fall_ticks=0
            for deadline in np.arange(0,arrivals[-1],.02):
                while index<len(times) and arrivals[index]<=deadline:
                    buffer.add(float(times[index]),poses[index]);index+=1
                if not buffer.samples:continue
                selected=clock.choose(float(deadline),buffer.samples[0][0],buffer.samples[-1][0])
                if selected is None:continue
                if previous is not None:holds+=int(selected-previous<1e-5)
                previous=selected;delays.append(deadline-selected)
                target,_=buffer.at(selected)
                if not tracker.ready:tracker.reset(target)
                errors.append(abs(tracker.data.qpos[7:]-target[7:]))
                velocities.append(tracker.data.qvel[6:].copy())
                tracker.step(buffer,selected);fall_ticks+=int(tracker.fallen)
            reports.append(dict(clip=clip,clock=label,ticks=len(delays),held_reference_ticks=holds,
                delay_median_s=float(np.median(delays)),joint_mae_rad=float(np.mean(errors)),
                physical_accel_rms=float(np.sqrt(np.mean((np.diff(velocities,axis=0)/.02)**2))),
                fall_ticks=fall_ticks,input_fps=float(1/np.median(np.diff(times))),
                protocol='Single MuJoCo scene, CPU SONIC; synthetic packet latency 150ms + 20ms*sin(3*t). Not measured network latency.'))
            print(reports[-1],flush=True)
    out=root/f'reference_timing_review_{args.input_fps:g}fps';out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':main()
