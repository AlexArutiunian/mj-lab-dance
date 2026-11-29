"""Finite physical navigation tests using the released SONIC policy, no Quest.

Writes metrics and actual simulated qpos trajectories, never personal camera data.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import mujoco
import onnxruntime
from scipy.spatial.transform import Rotation
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation
from .navigation_costmap import SceneCostmap,plan_path
from .autopilot import PathFollower

CASES={
    'sprint':([0,0],np.pi/2,[0,14],35),
    'straight':([0,0],0,[2,0],18),
    'north':([0,0],0,[0,3],28),
    'cafe':([0,0],0,[-6.5,4],45),
    'car':([-3.8,7],np.pi/2,[-3.8,17],65),
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['all',*CASES],default='all')
    parser.add_argument('--run',action='store_true',help='run-mode controller with braking and regulated 2.4m/s target')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--out',type=Path,default=Path('handshake_runs/autopilot'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    tracker=SonicTracker(inspire=True,device=args.device,scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,physics_dt=.004)
    navigation=Navigation(asynchronous=False);builder=SceneCostmap(tracker.model,tracker.data)
    model=tracker.model;robot=model.body('pelvis').id;results=[]
    source={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ['autopilot.py','navigation_costmap.py','sonic_tracker.py','sonic_navigation.py','district_scene.py']}
    policies={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [tracker.bundle/'model_encoder.onnx',tracker.bundle/'model_decoder.onnx',Path.home()/'.cache/g1-policies/sonic-low-latency/planner_sonic.onnx']}
    provenance=dict(mujoco=mujoco.__version__,onnxruntime=onnxruntime.__version__,device=args.device,
                    encoder_providers=tracker.encoder.get_providers(),decoder_providers=tracker.decoder.get_providers(),
                    source_sha256=source,policy_sha256=policies,planner_seed=11,physics_dt=.004,policy_dt=.02,num_envs=1,navigation_mode=2 if args.run else 1,max_speed_m_s=2.4 if args.run else .35)
    try:
        for name in CASES if args.case=='all' else [args.case]:
            start,yaw0,goal,limit=CASES[name]
            quat=Rotation.from_euler('z',yaw0).as_quat()[[3,0,1,2]]
            q=np.r_[*start,.78,quat,tracker.default];tracker.reset(q);navigation.enter(q,0);navigation.mode=2 if args.run else 1
            grid=builder.build(builder.snapshot(tracker.data),0)
            path,plan=plan_path(grid,start,goal);follower=PathFollower(path,max_speed=2.4 if args.run else .35)
            begin=time.monotonic();settled=None;arrived=False;minimum_z=.78;car_contacts=0;max_car_force=0.;trace=[]
            for i in range(round(limit/.02)):
                now=i*.02;yaw=Rotation.from_quat(tracker.data.qpos[[4,5,6,3]]).as_euler('xyz')[2]
                if i%25==0:grid=builder.build(builder.snapshot(tracker.data),now)
                command,state=follower.command(tracker.data.qpos[:2],yaw,grid,navigation.heading,float(np.linalg.norm(tracker.data.qvel[:2])))
                navigation.set_command(command,now)
                navigation.tick(np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]],tracker.data.time,now,.02)
                tracker.step(navigation,tracker.data.time);trace.append(tracker.data.qpos.copy());minimum_z=min(minimum_z,tracker.data.qpos[2])
                for k,contact in enumerate(tracker.data.contact):
                    ids=contact.geom;roots=model.body_rootid[model.geom_bodyid[ids]]
                    if robot in roots and any((model.geom(int(g)).name or '').startswith('parked_car') for g in ids):
                        car_contacts+=1;force=np.zeros(6);mujoco.mj_contactForce(model,tracker.data,k,force);max_car_force=max(max_car_force,np.linalg.norm(force[:3]))
                if i%100==0:print(name,round(now,1),tracker.data.qpos[:3].round(3).tolist(),state,flush=True)
                if tracker.fallen or state=='blocked':break
                if state=='arriving' and np.linalg.norm(tracker.data.qvel[:2])<.18:
                    if settled is None:settled=now
                    if now-settled>.6:arrived=True;break
                else:settled=None
            metrics=dict(case=name,start=start,goal=goal,arrived=arrived,fallen=bool(tracker.fallen),error_m=float(np.linalg.norm(tracker.data.qpos[:2]-goal)),
                         final_position=tracker.data.qpos[:3].tolist(),minimum_root_z=float(minimum_z),sim_seconds=float(tracker.data.time),
                         wall_seconds=time.monotonic()-begin,warnings=sum(w.number for w in tracker.data.warning),car_contacts=car_contacts,
                         max_car_force_n=float(max_car_force),last_state=state,**plan)
            results.append(metrics);print(json.dumps(metrics),flush=True)
            np.savez_compressed(args.out/(name+'_trace.npz'),qpos=np.asarray(trace,np.float32),dt=np.float32(.02),path=path)
            (args.out/'evaluation.json').write_text(json.dumps(dict(provenance=provenance,cases=results),indent=2))
            if not arrived or tracker.fallen or metrics['warnings'] or car_contacts:raise RuntimeError('Navigation validation failed: '+name)
    finally:navigation.close()


if __name__=='__main__':main()
