"""Small headless CPU policy gate. Never opens a renderer or initializes CUDA."""
import argparse,json,time,hashlib
from pathlib import Path
import mujoco,numpy as np
from .npc_policies import isolated_model,CpuPolicy
from .prepare_npc_policies import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=5);p.add_argument('--dt',type=float,default=.002);p.add_argument('--out',type=Path,default=Path('handshake_runs/npc_cpu_checks.json'));a=p.parse_args();results=[]
    for kind in ('h1','go2','go2_him','lite3','b2','go2w'):
        m=isolated_model(kind,a.dt);d=mujoco.MjData(m);controller=CpuPolicy(kind,m,d)
        initial=d.qpos[:3].copy();minimum=initial[2];times=[];start=time.perf_counter()
        stride=round(.02/a.dt)
        if abs(stride*a.dt-.02)>1e-9:raise ValueError('dt must divide 20 ms')
        for tick in range(round(a.seconds/a.dt)):
            if tick%stride==0:
                begin=time.perf_counter();controller.prepare(d.time);times.append((time.perf_counter()-begin)*1000)
            controller.apply();mujoco.mj_step(m,d);minimum=min(minimum,float(d.qpos[2]))
            if not np.isfinite(d.qpos).all():raise FloatingPointError(kind)
        fallen=minimum<(.65 if kind=='h1' else .16)
        assert not controller.torch.cuda.is_initialized()
        result=dict(robot=kind,device='cpu',cuda_initialized=False,mujoco=mujoco.__version__,seconds=a.seconds,physics_dt=a.dt,control_dt=.02,num_envs=1,seed=0,minimum_base_z=minimum,fallen=fallen,warnings=int(d.warning.number.sum()),distance_xy=float(np.linalg.norm(d.qpos[:2]-initial[:2])),wall_s=time.perf_counter()-start,inference_median_ms=float(np.median(times)),policy_sha256=hashlib.sha256((ROOT/kind/'policy.pt').read_bytes()).hexdigest())
        results.append(result);print(json.dumps(result),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(results,indent=2))
    if any(r['fallen'] or r['warnings'] for r in results):raise SystemExit('NPC gate failed')
if __name__=='__main__':main()
