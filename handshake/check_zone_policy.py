"""CPU-only real G1 Moves pause/resume against uninterrupted control."""
import argparse,copy,json,time
from pathlib import Path
from types import SimpleNamespace
import mujoco,numpy as np
from .g1_moves_npc import attach,Controller
from .zone_activity import Activity


def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=30);args=p.parse_args()
 spec=mujoco.MjSpec.from_string('''<mujoco><option timestep=".004"><flag sleep="enable"/></option><worldbody><geom type="plane" size="0 0 .1"/>
 <body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>''')
 row=('moves_dancer_a','J_Dance20_DWG',(25.,0.),0.);attach(spec,[row]);m=spec.compile();m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
 d=mujoco.MjData(m);c=Controller(m,d,*row);c.reset();mujoco.mj_forward(m,d)
 baseline=copy.copy(d);b=Controller(m,baseline,*row)
 a=Activity(SimpleNamespace(model=m,data=d));z=a.add('dance',['npc_moves_dancer_a_']);a.bind(c.name,'dance',c)
 max_q=0.;max_v=0.;max_jump=0.;max_restore=0.;pauses=0;begin=time.perf_counter()
 for tick in range(round(args.seconds/.02)):
  if tick>0 and tick%75==0:
   q=d.qpos[z.q].copy();v=d.qvel[z.v].copy();last=c.last.copy();clock=a.clock('dance',d.time)
   a.suspend('dance')
   assert z.paused
   for _ in range(50):
    c.prepare(d.time);c.apply();mujoco.mj_step(m,d)
   max_jump=max(max_jump,float(np.max(abs(d.qpos[z.q]-q))))
   np.testing.assert_array_equal(c.last,last)
   assert abs(a.clock('dance',d.time)-clock)<1e-9
   a.wake('dance');max_restore=max(max_restore,float(np.max(abs(d.qvel[z.v]-v))));pauses+=1
  c.prepare(d.time);b.prepare(baseline.time)
  for _ in range(5):
   c.apply();mujoco.mj_step(m,d);b.apply();mujoco.mj_step(m,baseline)
  max_q=max(max_q,float(np.max(abs(d.qpos[z.q]-baseline.qpos[z.q]))));max_v=max(max_v,float(np.max(abs(d.qvel[z.v]-baseline.qvel[z.v]))))
 result=dict(active_seconds=args.seconds,pauses=pauses,pause_qpos_drift_max=max_jump,velocity_restore_error_max=max_restore,
  comparison_qpos_max=max_q,comparison_qvel_max=max_v,failed=c.failed,baseline_failed=b.failed,
  fallen=c.fallen,baseline_fallen=b.fallen,warnings=int(d.warning.number.sum()),wall_s=time.perf_counter()-begin,
  mujoco=mujoco.__version__,physics_dt=.004,control_dt=.02,policy='J_Dance20_DWG',num_envs=1,device='cpu')
 result['pass']=bool(pauses>0 and max_jump==0 and max_restore==0 and not c.failed and not c.fallen and not b.failed and not b.fallen and result['warnings']==0)
 out=Path('handshake_runs/zone_policy');out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 if not result['pass']:raise SystemExit(1)


if __name__=='__main__':main()
