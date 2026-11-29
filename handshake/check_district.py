"""Finite reproducible checks for the expanded simulation district."""
import time,json,mujoco,numpy as np,argparse
from pathlib import Path
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation
from .bar_interaction import BarPour
parser=argparse.ArgumentParser(description='Finite district physics probe with actual source assets and SONIC; no Quest connection.')
parser.add_argument('--render',action='store_true',help='Save eight static scene previews')
parser.add_argument('--out',type=Path,default=Path('handshake_runs/district'));parser.add_argument('--seconds',type=float,default=5.)
args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
start=time.monotonic();t=SonicTracker(inspire=True,device='cpu',scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,physics_dt=.004)
build=time.monotonic()-start;print('compiled',build,flush=True)
# All passive mechanisms must actually respond to force through MuJoCo.
probes={}
for name,force in [('restaurant_door_leaf_joint',-15),('hall_sliding_slide_joint',30),('hall_turnstile_gate_joint',8),('hall_revolving_wings_joint',15),('freight_wagon_door_l_joint',80)]:
 d=mujoco.MjData(t.model);j=t.model.joint(name);d.qfrc_applied[j.dofadr[0]]=force
 for _ in range(250):mujoco.mj_step(t.model,d)
 value=float(d.qpos[j.qposadr[0]]);probes[name]=value;print(name,value,flush=True)
 assert abs(value)>.05,name
# Use the actual released planner and tracker, no forces on the robot.
q=np.r_[t.data.qpos[:7],t.data.qpos[t.body_q]];q[:3]=[0,0,.78];q[3:7]=[1,0,0,0];q[7:]=t.default;t.reset(q)
n=Navigation(asynchronous=False);n.enter(q,0);n.mode=1
bar=BarPour(t.model);start=time.monotonic();warnings0=sum(w.number for w in t.data.warning)
for i in range(round(args.seconds/.02)):
 now=i*.02;n.set_command([.25,0,0],now);n.tick(np.r_[t.data.qpos[:7],t.data.qpos[t.body_q]],t.data.time,now,.02);t.step(n,t.data.time);bar.update(t.data)
 assert not t.fallen
wall=time.monotonic()-start
metrics=dict(build_seconds=build,ngeom=t.model.ngeom,nmesh=t.model.nmesh,nq=t.model.nq,door_force_probes=probes,policy_seconds=round(args.seconds/.02)*.02,wall_seconds=wall,falls=int(t.fallen),warnings=sum(w.number for w in t.data.warning)-warnings0,root=t.data.qpos[:3].tolist(),bar=bar.state())
assert metrics['warnings']==0,metrics
(out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'world_info.json').write_text(json.dumps(t.world_info,indent=2));print(json.dumps(metrics),flush=True)

n.close() if hasattr(n,'close') else None

if args.render:
 from .render_district import render_previews
 render_previews(t.model,out)
