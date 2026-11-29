"""Convert a recorded G1 pose stream and evaluate the official ProtoMotions tracker.

Uses the upstream MuJoCo control loop, with explicit effort limits and local
measurement hooks. No state overwrite is used after episode initialization.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proto',type=Path,default=Path('/home/al/Github/ProtoMotions'))
    p.add_argument('--source',type=Path,required=True,help='Composed motion.npz')
    p.add_argument('--source-xml',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start',type=float,default=0,help='Seconds in source_time_s')
    p.add_argument('--end',type=float,default=float('inf'))
    p.add_argument('--view',action='store_true')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.proto))
    from deployment.contract import DeploymentContract
    from deployment import test_tracker_mujoco as runner
    from deployment.motion_utils import MotionPlayer
    policy=args.proto/'data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.onnx'
    contract=DeploymentContract.from_yaml(str(policy.with_suffix('.yaml')))
    dt=contract.timing.control_dt
    source_model=mujoco.MjModel.from_xml_path(str(args.source_xml.resolve()))
    model,data=runner.load_mujoco_model(contract.robot.mjcf_path,contract.control.stiffness,
                                      contract.control.damping,contract.timing.physics_dt)
    joint_names=contract.robot.joint_names;body_names=contract.robot.body_names
    assert tuple(model.joint(i).name for i in range(1,model.njnt))==tuple(joint_names)
    body_ids=[model.body(name).id for name in body_names]
    addresses=[source_model.joint(name).qposadr[0] for name in joint_names]
    with np.load(args.source) as src:
        st=src['source_time_s'];q=src['qpos'];ids=np.flatnonzero((st>=args.start)&(st<=args.end))
    if len(ids)<3:raise ValueError('Need at least three recorded frames')
    st=st[ids];q=q[ids]
    if not np.all(np.diff(st)>0):raise ValueError('Source timestamps must increase')
    times=np.arange(0,st[-1]-st[0]+1e-9,dt);query=st[0]+times
    positions=np.stack([np.interp(query,st,q[:,a]) for a in addresses],axis=1)
    velocities=np.gradient(positions,dt,axis=0)
    root=np.stack([np.interp(query,st,q[:,a]) for a in range(3)],axis=1)
    rotations=Slerp(st,Rotation.from_quat(q[:,[4,5,6,3]]))(query).as_quat()
    reference=[];body_pos=[];body_rot=[]
    for xyz,quat,joints in zip(root,rotations,positions):
        data.qpos[:3]=xyz;data.qpos[3:7]=quat[[3,0,1,2]];data.qpos[7:]=joints
        mujoco.mj_forward(model,data)
        reference.append(data.qpos.copy());body_pos.append(data.xpos[body_ids].copy())
        body_rot.append(data.xquat[body_ids][:,[1,2,3,0]].copy())
    body_pos=np.asarray(body_pos);body_rot=np.asarray(body_rot)
    angular=np.zeros(body_pos.shape)
    for b in range(len(body_names)):
        rs=Rotation.from_quat(body_rot[:,b]);angular[:-1,b]=(rs[1:]*rs[:-1].inv()).as_rotvec()/dt
    angular[-1]=angular[-2]
    cache=dict(dof_pos=positions.astype(np.float32),dof_vel=velocities.astype(np.float32),
               body_pos=body_pos.astype(np.float32),body_rot=body_rot.astype(np.float32),
               body_vel=np.gradient(body_pos,dt,axis=0).astype(np.float32),
               body_ang_vel=angular.astype(np.float32),control_dt=dt,num_frames=len(times))
    cache_path=args.out/'reference.50fps.pt';torch.save(cache,cache_path)
    # Official MJLab converter consumes root xyz, xyzw, then the named 29 joints.
    np.savetxt(args.out/'reference_g1_xyzw_50fps.csv',
               np.concatenate([root,rotations,positions],axis=1),delimiter=',',fmt='%.9g')
    player=MotionPlayer(str(cache_path),control_dt=dt)
    assert np.allclose(player.get_state_at_frame(0)['dof_pos'],positions[0])
    actual=[];actual_bodies=[];torques=[];load=runner.load_mujoco_model;read=runner.read_robot_state
    efforts=np.asarray(contract.control.effort_limits)
    def load_limited(*a,**kw):
        m,d=load(*a,**kw)
        m.actuator_forcelimited[:]=1;m.actuator_forcerange[:]=np.stack([-efforts,efforts],axis=1)
        return m,d
    def measure(d,*a,**kw):
        result=read(d,*a,**kw)
        if not np.isfinite(d.qpos).all():raise FloatingPointError('Nonfinite physical state')
        actual.append(d.qpos.copy());actual_bodies.append(d.xpos[body_ids].copy())
        torques.append(d.actuator_force.copy())
        return result
    runner.load_mujoco_model=load_limited;runner.read_robot_state=measure
    session=runner.ort.InferenceSession
    def cpu_session(*a,**kw):
        opts=runner.ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        kw['sess_options']=opts;kw['providers']=['CPUExecutionProvider'];return session(*a,**kw)
    runner.ort.InferenceSession=cpu_session
    runner.run(str(policy),str(cache_path),num_loops=1,render=args.view,realtime=args.view)
    actual=np.asarray(actual);actual_bodies=np.asarray(actual_bodies);torques=np.asarray(torques)
    n=len(actual);reference=np.asarray(reference)[:n]
    np.savez_compressed(args.out/'rollout.npz',time_s=times[:n],source_time_s=query[:n],
                        actual_qpos=actual,reference_qpos=reference,actuator_force=torques,
                        joint_names=joint_names,body_names=body_names)
    errors={};relative_errors={}
    torso=body_names.index('torso_link')
    for name in ['left_wrist_yaw_link','right_wrist_yaw_link','left_ankle_roll_link','right_ankle_roll_link','torso_link']:
        b=body_names.index(name);distance=np.linalg.norm(actual_bodies[:,b]-body_pos[:n,b],axis=1)
        errors[name]={'mean_m':float(distance.mean()),'p95_m':float(np.percentile(distance,95))}
        relative=(actual_bodies[:,b]-actual_bodies[:,torso])-(body_pos[:n,b]-body_pos[:n,torso])
        relative_distance=np.linalg.norm(relative,axis=1)
        relative_errors[name]={'mean_m':float(relative_distance.mean()),'p95_m':float(np.percentile(relative_distance,95))}
    pelvis=body_names.index('pelvis');torso=body_names.index('torso_link')
    low=(actual_bodies[:,pelvis,2]<.35)&(actual_bodies[:,torso,2]<.30)
    longest=run=0
    for flag in low:
        run=run+1 if flag else 0;longest=max(longest,run)
    report=dict(frames=n,duration_s=n*dt,physics_dt=contract.timing.physics_dt,control_dt=dt,
                source=str(args.source.resolve()),source_interval_s=[float(st[0]),float(st[-1])],
                policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                source_xml_sha256=hashlib.sha256(args.source_xml.read_bytes()).hexdigest(),
                mujoco=mujoco.__version__,device='CPU ONNX',effort_limits_applied=True,
                pelvis_min_m=float(actual_bodies[:,pelvis,2].min()),fall=bool(longest*dt>=.5),
                fall_definition='pelvis <0.35 m AND torso <0.30 m for >=0.50 s',
                joint_error_mae_rad=float(np.abs(actual[:,7:]-reference[:,7:]).mean()),
                body_error_world=errors,body_error_torso_translation_removed=relative_errors,
                root_xy_drift_m=float(np.linalg.norm(actual[-1,:2]-actual[0,:2])),
                finite=bool(np.isfinite(actual).all()),
                limitation='One recorded clip, original anchored root. Stock rubber hands, not Inspire dynamics. No training performed.')
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
