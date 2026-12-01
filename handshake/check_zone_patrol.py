"""One physical SONIC patrol: explicit pause/resume qualification, no game ports."""
import argparse,copy,json,tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import mujoco,numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation,NeuralPlanner
from .crowd_scene import add_residents
from .crowd_layout import Resident
from .zone_activity import Activity


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=20);args=p.parse_args()
 h=SonicTracker(physics_dt=.004,device='cuda',inspire=True)
 with tempfile.TemporaryDirectory() as folder:
  xml=Path(folder)/'base.xml';mujoco.mj_saveLastXML(str(xml),h.model)
  spec=mujoco.MjSpec.from_file(str(xml));add_residents(spec,[Resident('probe','walk',(25.,0.))]);m=spec.compile()
 m.opt.enableflags|=int(mujoco.mjtEnableBit.mjENBL_SLEEP);m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
 d=mujoco.MjData(m);h.model=m;h.data=d
 c=copy.copy(h);c.inspire=False;c.crowd=None;c.players=None
 c.root_q=int(m.joint('npc_probe_floating_base_joint').qposadr[0]);c.root_v=int(m.joint('npc_probe_floating_base_joint').dofadr[0])
 names=[h.model.joint(int(h.model.dof_jntid[v])).name for v in h.body_v]
 c.body_q=np.array([m.joint('npc_probe_'+name).qposadr[0] for name in names]);c.body_v=np.array([m.joint('npc_probe_'+name).dofadr[0] for name in names])
 c.body_a=np.array([m.actuator('npc_probe_'+m.actuator(int(a)).name).id for a in h.body_a])
 m.dof_armature[c.body_v]=m.dof_armature[h.body_v];c.timings=deque(maxlen=100)
 q=np.r_[25,0,.78,1,0,0,0,c.default];d.qpos[c.root_q:c.root_q+7]=q[:7];d.qpos[c.body_q]=q[7:];c._reset_feedback(q);mujoco.mj_forward(m,d)
 planner=NeuralPlanner(device='cuda');nav=Navigation(planner,asynchronous=False);nav.enter(q,0)
 activity=Activity(SimpleNamespace(model=m,data=d));z=activity.add('patrol',['npc_probe_']);drift=restore=0.;pauses=0
 try:
  for tick in range(round(args.seconds/.02)):
   if tick and tick%75==0:
    before=d.qpos[z.q].copy();velocity=d.qvel[z.v].copy();activity.suspend('patrol')
    for _ in range(50):mujoco.mj_step(m,d)
    drift=max(drift,float(np.max(abs(d.qpos[z.q]-before))));activity.wake('patrol')
    restore=max(restore,float(np.max(abs(d.qvel[z.v]-velocity))));pauses+=1
   local=activity.clock('patrol',d.time);actual=np.r_[d.qpos[c.root_q:c.root_q+7],d.qpos[c.body_q]]
   nav.set_command([.38,0,0],local);nav.tick(actual,local,local,.02);target=c.compute_control(nav,local)
   for _ in range(5):
    d.ctrl[c.body_a]=np.clip((target-d.qpos[c.body_q])*c.kp-d.qvel[c.body_v]*c.kd,-c.effort,c.effort);mujoco.mj_step(m,d)
  r=dict(active_seconds=args.seconds,pauses=pauses,qpos_drift_max=drift,velocity_restore_error_max=restore,root_z=float(d.qpos[c.root_q+2]),warnings=int(d.warning.number.sum()),finite=bool(np.isfinite(d.qpos).all()))
  r['pass']=bool(pauses>0 and drift==0 and restore==0 and r['root_z']>.6 and r['warnings']==0 and r['finite'])
  out=Path('handshake_runs/optimization/patrol_pause.json');out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
  if not r['pass']:raise SystemExit(1)
 finally:nav.close()


if __name__=='__main__':main()
