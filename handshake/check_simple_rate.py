"""One physical G1 on a floor: raw throughput and paced 50Hz navigation."""
import hashlib,json,time
from pathlib import Path
import mujoco,numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation,NeuralPlanner,PLANNER


def main():
    h=SonicTracker(physics_dt=.004,device='cuda')
    p=NeuralPlanner(device='cuda')
    q=np.r_[0,0,.78,1,0,0,0,h.default]
    # Model loading and planner warmup are outside the timed runs.
    p.generate(np.repeat(q[None],4,axis=0),.4,np.array([1.,0,0]),0.,2)
    results=[]
    for paced,seconds in [(False,10),(True,20)]:
        h.reset(q)
        n=Navigation(p,asynchronous=paced);n.enter(q,0)
        samples=[];low=10.;late=0;begin=time.perf_counter()
        try:
            for i in range(round(seconds/.02)):
                if paced:
                    remaining=begin+i*.02-time.perf_counter()
                    if remaining>0:time.sleep(remaining)
                start=time.perf_counter();t=h.data.time
                n.set_command([.4,0,0],t)
                n.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],t,t,.02)
                h.step(n,t)
                samples.append((time.perf_counter()-start)*1000)
                if paced and time.perf_counter()>begin+(i+1)*.02:late+=1
                low=min(low,float(h.data.qpos[2]))
            if paced:
                remaining=begin+seconds-time.perf_counter()
                if remaining>0:time.sleep(remaining)
            wall=time.perf_counter()-begin
            result=dict(paced=paced,sim_seconds=float(h.data.time),wall_seconds=wall,
                        control_hz=len(samples)/wall,realtime_factor=h.data.time/wall,
                        work_median_ms=float(np.median(samples)),work_p95_ms=float(np.percentile(samples,95)),
                        work_max_ms=max(samples),deadline_misses=late if paced else None,
                        min_root_z=low,fallen=bool(h.fallen),warnings=int(h.data.warning.number.sum()),
                        finite=bool(np.isfinite(h.data.qpos).all()),planner_error=n.error,
                        xy=h.data.qpos[:2].tolist())
            results.append(result);print(json.dumps(result),flush=True)
        finally:n.close()
    output=dict(mujoco=mujoco.__version__,num_envs=1,scene='one G1 + floor, no NPC/video/network',
                device='cuda',physics_dt=.004,control_dt=.02,random_seed=p.seed,
                planner_sha256=hashlib.sha256(PLANNER.read_bytes()).hexdigest(),cases=results)
    out=Path('handshake_runs/simple_rate');out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(output,indent=2)+'\n')
    if any(r['fallen'] or r['warnings'] or not r['finite'] or r['planner_error'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
