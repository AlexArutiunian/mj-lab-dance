"""CPU boxing pair: repeated explicit zone pauses, no external forces/reset."""
import json
from pathlib import Path
from types import SimpleNamespace
import mujoco,numpy as np
from .crowd_layout import RESIDENTS
from .crowd_scene import add_residents
from .crowd_boxing import Boxing
from .zone_activity import Activity


def main():
 spec=mujoco.MjSpec.from_string('''<mujoco><option timestep=".004"><flag sleep="enable"/></option><worldbody><geom type="plane" size="0 0 .1"/>
 <body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>''')
 rows=[r for r in RESIDENTS if r.role=='spar'];add_residents(spec,rows);m=spec.compile();m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST;d=mujoco.MjData(m)
 c=Boxing(m,d,rows);a=Activity(SimpleNamespace(model=m,data=d));z=a.add('boxing',['npc_'+r.name+'_' for r in rows]);a.bind('boxing','boxing',c)
 drift=restore=0.;pauses=0
 for tick in range(1500):
  if tick>0 and tick%75==0:
   q=d.qpos[z.q].copy();v=d.qvel[z.v].copy();last=[r['last'].copy() for r in c.rows]
   a.suspend('boxing');assert z.paused
   for _ in range(50):c.prepare(d.time);c.apply();mujoco.mj_step(m,d)
   drift=max(drift,float(np.max(abs(d.qpos[z.q]-q))))
   for old,r in zip(last,c.rows):np.testing.assert_array_equal(old,r['last'])
   a.wake('boxing');restore=max(restore,float(np.max(abs(d.qvel[z.v]-v))));pauses+=1
  c.prepare(d.time)
  for _ in range(5):c.apply();mujoco.mj_step(m,d)
 result=dict(active_seconds=30,pauses=pauses,qpos_drift_max=drift,velocity_restore_error_max=restore,fallen=[r['fallen'] for r in c.rows],warnings=int(d.warning.number.sum()),mujoco=mujoco.__version__,physics_dt=.004,control_dt=.02,num_envs=1,device='cpu')
 result['pass']=bool(drift==0 and restore==0 and not any(result['fallen']) and result['warnings']==0)
 out=Path('handshake_runs/zone_boxing');out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 if not result['pass']:raise SystemExit(1)


if __name__=='__main__':main()
