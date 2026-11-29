"""Finite speed sweep using the real SONIC planner and tracker on flat ground."""
import argparse,json,time,hashlib
from pathlib import Path
import mujoco,numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--speeds',nargs='+',type=float,default=[1.6,2.,2.4,2.8,3.2]);p.add_argument('--seconds',type=float,default=20);p.add_argument('--device',default='cuda');p.add_argument('--out',type=Path,default=Path('handshake_runs/running/sweep'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    x=SonicTracker(inspire=True,device=a.device,physics_dt=.004);nav=Navigation(asynchronous=False)
    # Benchmark explicitly lifts only the command clamp, not the policy or PD.
    def command(values,now):nav.command=np.asarray(values,float);nav.last_input=now;return True
    nav.set_command=command;results=[]
    try:
        for speed in a.speeds:
            q=np.r_[0,0,.78,1,0,0,0,x.default];x.reset(q);nav.enter(q,0);nav.mode=2
            minimum=.78;up_min=1.;rows=[];fallen=False;start=time.perf_counter()
            for i in range(round(a.seconds/.02)):
                t=x.data.time;nav.set_command([speed if t<a.seconds-3 else 0,0,0],t)
                nav.tick(np.r_[x.data.qpos[:7],x.data.qpos[x.body_q]],t,t,.02);x.step(nav,t)
                z=float(x.data.qpos[2]);up=1-2*float(x.data.qpos[4]**2+x.data.qpos[5]**2);minimum=min(minimum,z);up_min=min(up_min,up)
                rows.append(np.r_[x.data.time,x.data.qpos[:7],x.data.qpos[x.body_q],x.data.qvel[:3]])
                if z<.5 or up<.6:fallen=True;break
            trace=np.array(rows);window=trace[(trace[:,0]>=7)&(trace[:,0]<=a.seconds-4)]
            result=dict(command_m_s=speed,achieved_mean_m_s=float(np.mean(window[:,-3])) if len(window) else None,minimum_root_z=minimum,minimum_upright_z=up_min,fallen=fallen,
                        sim_seconds=float(x.data.time),wall_seconds=time.perf_counter()-start,warnings=sum(w.number for w in x.data.warning),final_speed_m_s=float(np.linalg.norm(x.data.qvel[:2])))
            results.append(result);np.savez_compressed(a.out/f'run_{speed:g}.npz',states=trace,dt=.02);print(json.dumps(result),flush=True)
        provenance=dict(mujoco=mujoco.__version__,device=a.device,providers=x.encoder.get_providers(),num_envs=1,seed=11,physics_dt=.004,policy_dt=.02,
                        policy_sha256={n:hashlib.sha256((x.bundle/n).read_bytes()).hexdigest() for n in ['model_encoder.onnx','model_decoder.onnx']})
        (a.out/'metrics.json').write_text(json.dumps(dict(provenance=provenance,runs=results),indent=2))
    finally:nav.close()
if __name__=='__main__':main()
