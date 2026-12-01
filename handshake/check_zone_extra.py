"""CPU H1/Go2/Lite3 policies with repeated explicit regional simulation pauses."""
import json,os
from pathlib import Path
from types import SimpleNamespace
import mujoco,numpy as np
from .extra_npcs import attach,ExtraCrowd
from .zone_activity import Activity


def main():
 os.environ['G1_NPC_POPULATION']='compact'
 spec=mujoco.MjSpec.from_string('''<mujoco><option timestep=".004"><flag sleep="enable"/></option><worldbody><geom type="plane" size="0 0 .1"/>
 <body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>''')
 attach(spec);m=spec.compile();m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST;d=mujoco.MjData(m)
 c=ExtraCrowd(m,d);a=Activity(SimpleNamespace(model=m,data=d))
 for name in c.groups:a.add(name,['npc_'+row['resident'].name+'_' for row in c.rows if row['activity_zone']==name])
 c.activity=a;drift=restore=0.;pauses=0
 for tick in range(1500):
  if tick and tick%75==0:
   snapshots={}
   for name,z in a.zones.items():
    snapshots[name]=(d.qpos[z.q].copy(),d.qvel[z.v].copy());a.suspend(name);assert z.paused
   for _ in range(50):c.prepare(d.time);c.apply();mujoco.mj_step(m,d)
   for name,z in a.zones.items():
    q,v=snapshots[name];drift=max(drift,float(np.max(abs(d.qpos[z.q]-q))));a.wake(name)
    restore=max(restore,float(np.max(abs(d.qvel[z.v]-v))));pauses+=1
  c.prepare(d.time)
  for _ in range(5):c.apply();mujoco.mj_step(m,d)
 result=dict(active_seconds=30,pauses=pauses,qpos_drift_max=drift,velocity_restore_error_max=restore,fallen=[row['resident'].name for row in c.rows if row['fallen']],warnings=int(d.warning.number.sum()),finite=bool(np.isfinite(d.qpos).all()))
 result['pass']=bool(pauses>0 and drift==0 and restore==0 and not result['fallen'] and result['warnings']==0 and result['finite'])
 out=Path('handshake_runs/optimization/extra_pause.json');out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
 if not result['pass']:raise SystemExit(1)


if __name__=='__main__':main()
