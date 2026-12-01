"""Bounded skating qualification of the common-world adapter, not exact-circle tracking."""
import argparse,json,time
from pathlib import Path
import mujoco,numpy as np
from .husky_npc import attach,HuskyCrowd,CENTER


def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=360);p.add_argument('--seeds',type=int,default=3);p.add_argument('--out',type=Path,default=Path('handshake_runs/husky_city'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 s=mujoco.MjSpec.from_string('<mujoco><option timestep=".004" iterations="10" ls_iterations="20" integrator="implicitfast"/><worldbody><geom type="plane" size="0 0 .1"/><body name="hero" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>');attach(s);m=s.compile();results=[]
 for seed in range(a.seeds):
  d=mujoco.MjData(m);h=HuskyCrowd(m,d);d.qpos[h.c.rq:h.c.rq+2]+=np.random.default_rng(seed).uniform(-.001,.001,2);mujoco.mj_forward(m,d);trace=[];timings=[]
  for k in range(round(a.seconds/.02)):
   t=time.perf_counter();h.prepare(d.time)
   for _ in range(5):h.apply();mujoco.mj_step(m,d)
   timings.append((time.perf_counter()-t)*1000);trace.append(d.qpos.copy())
   if h.failed or not np.isfinite(d.qpos).all():break
  r=dict(h.status()[0],seed=seed,seconds=float(d.time),warnings=int(d.warning.number.sum()),finite=bool(np.isfinite(d.qpos).all()),p95_ms=float(np.percentile(timings,95)))
  r['pass']=bool(not r['failed'] and r['warnings']==0 and r['finite'] and r['laps']>=6 and r['max_radius_m']<13.4 and r['wheel_drive_force_max']==0)
  results.append(r);np.savez_compressed(a.out/f'seed{seed}.npz',qpos=trace,dt=.02);print(json.dumps(r),flush=True)
 result=dict(mujoco=mujoco.__version__,dt=.004,control_dt=.02,integrator='implicitfast',num_envs=1,device='cpu',objective='Stay within skating annulus; at least six continuous laps. Exact radius10.5m tracking is NOT claimed.',cases=results,pass_all=all(r['pass'] for r in results));(a.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
 if not result['pass_all']:raise SystemExit(1)
if __name__=='__main__':main()
