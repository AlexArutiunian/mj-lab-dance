#!/usr/bin/env python3
"""Two trained G1 policies sharing one MJLab/MuJoCo contact world."""
from __future__ import annotations
import argparse, copy
from pathlib import Path
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import load_env_cfg
from src.tasks.tracking.mdp import MotionCommandCfg
import src.tasks  # noqa: F401

from boxing_policy import Actor

def transformed_motion(src: Path, dst: Path, x: float, rotate: bool) -> None:
    with np.load(src) as d: out={k:d[k].copy() for k in d.files}
    pos=out['body_pos_w']; quat=out['body_quat_w']; lv=out['body_lin_vel_w']; av=out['body_ang_vel_w']
    # Express the motion around its initial pelvis before placing the two robots.
    pos[...,0:2] -= pos[0,0,0:2].copy()
    if rotate:
        pos[...,0:2] *= -1; lv[...,0:2] *= -1; av[...,0:2] *= -1
        # left-multiply every wxyz quaternion by 180 degrees around z: [0,0,0,1].
        w,x,yq,z=np.moveaxis(quat,-1,0); quat[...] = np.stack((-z,-yq,x,w),axis=-1)
    pos[...,0] += x
    np.savez_compressed(dst,**out)

def set_asset(term, entity: str) -> None:
    term.params['asset_cfg']=SceneEntityCfg(entity)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--motion',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--separation',type=float,required=True); p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--inward-force',type=float,default=0.0,
                   help='Constant force in newtons on each torso, pushing the robots toward each other')
    p.add_argument('--target-distance',type=float,default=0.55,
                   help='Horizontal separation below which the inward force turns off')
    p.add_argument('--tether-gain',type=float,default=30.0,
                   help='Inward-force gain in newtons per metre beyond target distance')
    a=p.parse_args(); a.out.parent.mkdir(parents=True,exist_ok=True)
    ma=a.out.with_name(a.out.stem+'_a_motion.npz'); mb=a.out.with_name(a.out.stem+'_b_motion.npz')
    transformed_motion(a.motion,ma,-a.separation/2,False); transformed_motion(a.motion,mb,a.separation/2,True)
    base=load_env_cfg('Unitree-G1-Tracking-No-State-Estimation',play=True)
    robot_cfg=base.scene.entities['robot']
    base.scene.entities={'robot_a':copy.deepcopy(robot_cfg),'robot_b':copy.deepcopy(robot_cfg)}
    base.scene.num_envs=1; base.scene.sensors=(); base.events={}; base.rewards={}; base.terminations={}
    base.sim.nconmax=512; base.sim.njmax=4096
    base.actions={}; base.commands={}; base.observations={}
    for tag,motion in [('a',ma),('b',mb)]:
        entity=f'robot_{tag}'; action_name=f'action_{tag}'; command_name=f'motion_{tag}'
        act=copy.deepcopy(load_env_cfg('Unitree-G1-Tracking-No-State-Estimation').actions['joint_pos'])
        assert isinstance(act,JointPositionActionCfg); act.entity_name=entity; base.actions[action_name]=act
        cmd=copy.deepcopy(load_env_cfg('Unitree-G1-Tracking-No-State-Estimation',play=True).commands['motion'])
        cmd.entity_name=entity; cmd.motion_file=str(motion)
        cmd.sampling_mode='start'; cmd.pose_range={}; cmd.velocity_range={}; cmd.joint_position_range=(0.,0.)
        base.commands[command_name]=cmd
        src=load_env_cfg('Unitree-G1-Tracking-No-State-Estimation',play=True).observations['actor']
        terms=copy.deepcopy(src.terms)
        terms['command'].params['command_name']=command_name
        terms['motion_anchor_ori_b'].params['command_name']=command_name
        terms['base_ang_vel'].params['sensor_name']=f'{entity}/imu_ang_vel'
        for key in ('joint_pos','joint_vel'): set_asset(terms[key],entity)
        terms['actions'].params['action_name']=action_name
        base.observations[f'actor_{tag}']=ObservationGroupCfg(terms=terms,concatenate_terms=True,enable_corruption=False)
    base.viewer.entity_name='robot_a'; base.viewer.body_name='torso_link'
    env=ManagerBasedRlEnv(cfg=base,device='cuda:0'); actor=Actor(a.checkpoint)
    robot_a=env.unwrapped.scene['robot_a']; robot_b=env.unwrapped.scene['robot_b']
    torso_a=robot_a.body_names.index('torso_link'); torso_b=robot_b.body_names.index('torso_link')
    force_a=torch.zeros((1,1,3),device=env.device)
    force_b=torch.zeros((1,1,3),device=env.device)
    zero_torque=torch.zeros((1,1,3),device=env.device)
    qpos=[]; env.obs_buf=env.observation_manager.compute(update_history=True)
    try:
      for _ in range(a.steps):
        # A soft horizontal tether: pull toward the opponent only after they drift apart.
        delta=robot_b.data.root_link_pos_w[:,:2]-robot_a.data.root_link_pos_w[:,:2]
        distance=torch.linalg.vector_norm(delta,dim=1,keepdim=True)
        direction=delta/torch.clamp(distance,min=1e-6)
        magnitude=torch.clamp((distance-a.target_distance)*a.tether_gain,
                              min=0.0,max=a.inward_force)
        force_a.zero_(); force_b.zero_()
        force_a[0,0,:2]=(direction*magnitude)[0]
        force_b[0,0,:2]=-(direction*magnitude)[0]
        robot_a.write_external_wrench_to_sim(force_a,zero_torque,body_ids=[torso_a])
        robot_b.write_external_wrench_to_sim(force_b,zero_torque,body_ids=[torso_b])
        obs=env.obs_buf
        aa=torch.from_numpy(actor(obs['actor_a'][0].cpu().numpy())).to(env.device).unsqueeze(0)
        ab=torch.from_numpy(actor(obs['actor_b'][0].cpu().numpy())).to(env.device).unsqueeze(0)
        env.step(torch.cat((aa,ab),dim=1)); qpos.append(env.unwrapped.sim.data.qpos[0].cpu().numpy().copy())
    finally: env.close()
    np.savez_compressed(a.out,qpos=np.stack(qpos),fps=np.array([50.]),
                        separation=np.array([a.separation]),inward_force_n=np.array([a.inward_force]),
                        target_distance_m=np.array([a.target_distance]),
                        tether_gain_n_per_m=np.array([a.tether_gain]))
    print(a.out, np.stack(qpos).shape)
if __name__=='__main__': main()
