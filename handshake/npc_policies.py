"""CPU-only simulation adapters for pinned H1 and Go2 public policies."""
from pathlib import Path
import os,hashlib
import xml.etree.ElementTree as ET
from collections import deque
from functools import lru_cache
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
import yaml
from .prepare_npc_policies import ROOT,POLICY_SHA256

MODELS=Path(os.environ.get('G1_UNITREE_MODELS','/home/al/Github/g1-dance-pipeline/deployment/source/unitree_mujoco/unitree_robots'))


def robot_xml(kind):
    if kind=='go2_him':kind='go2'
    if kind not in ('h1','go2','h2','lite3','b2','go2w'):raise ValueError('Unsupported NPC robot '+kind)
    path=ROOT/kind/'robot.xml' if kind in ('h1','lite3') else MODELS/kind/('h2_mujoco.xml' if kind=='h2' else kind+'.xml')
    root=ET.parse(path).getroot()
    meshdir=(path.parent/root.find('compiler').get('meshdir','assets')).resolve() if kind!='h1' else MODELS/kind/'assets'
    for mesh in root.findall('asset/mesh'):
        destination=meshdir/mesh.get('file')
        if not destination.is_file():raise FileNotFoundError(destination)
        mesh.set('file',str(destination))
    root.find('compiler').attrib.pop('meshdir',None)
    return root


def isolated_model(kind,timestep=.002):
    root=robot_xml(kind)
    for key in list(root.findall('keyframe')):root.remove(key)
    world=root.find('worldbody')
    ET.SubElement(world,'geom',name='npc_test_floor',type='plane',size='0 0 .1',friction='1 .005 .0001')
    model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    model.opt.timestep=timestep
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return model


class CpuPolicy:
    def __init__(self,kind,model,data,prefix='',root_name_override=None):
        import torch
        torch.set_num_threads(1)
        self.torch=torch;self.kind=kind;self.model=model;self.data=data
        config=yaml.safe_load((ROOT/kind/'config.yaml').read_text())
        if kind in ('go2','go2_him','lite3','b2','go2w'):
            self.config=next(iter(config.values()));base=yaml.safe_load((ROOT/kind/'base.yaml').read_text())['go2' if kind=='go2_him' else kind]
            names=[base['joint_names'][i] for i in self.config['joint_mapping']];root_name='TORSO' if kind=='lite3' else 'base_link'
            self.default=np.array(self.config['default_dof_pos']);self.kp=np.array(self.config['rl_kp']);self.kd=np.array(self.config['rl_kd'])
            self.scale=np.array(self.config['action_scale']);self.effort=np.array(self.config['torque_limits'])
        elif kind=='h1':
            self.config=config;root_name='pelvis'
            names=[el.get('name') for el in robot_xml(kind).findall('.//joint') if el.get('name') and el.get('type')!='free']
            self.default=np.array(config['default_angles']);self.kp=np.array(config['kps']);self.kd=np.array(config['kds']);self.scale=config['action_scale'];self.effort=np.array([200,200,200,300,40]*2)
        else:raise ValueError(kind)
        self.root_body=model.body(prefix+(root_name_override or root_name)).id
        free=int(model.body_jntadr[self.root_body]);assert model.jnt_type[free]==mujoco.mjtJoint.mjJNT_FREE
        self.root_q=int(model.jnt_qposadr[free]);self.root_v=int(model.jnt_dofadr[free])
        if kind=='go2w':names=[n.replace('_foot_joint','_wheel_joint') for n in names]
        joints=[model.joint(prefix+n).id for n in names]
        self.qa=model.jnt_qposadr[joints];self.va=model.jnt_dofadr[joints]
        self.aids=np.array([int(np.flatnonzero(model.actuator_trnid[:,0]==j).item()) for j in joints])
        self.gear=model.actuator_gear[self.aids,0]
        if np.any(self.gear==0):raise ValueError('Zero actuator gear')
        if hashlib.sha256((ROOT/kind/'policy.pt').read_bytes()).hexdigest()!=POLICY_SHA256[kind]:raise ValueError('Unexpected NPC policy hash')
        self.actor=torch.jit.load(str(ROOT/kind/'policy.pt'),map_location='cpu').eval() if kind=='h1' else load_actor(kind)
        if any(p.device.type!='cpu' for p in self.actor.parameters()):raise RuntimeError('NPC policy must stay on CPU')
        self.wheels=np.array(self.config.get('wheel_indices',[]),dtype=int)
        self.last=np.zeros(len(names));self.target=self.default.copy();self.velocity_target=np.zeros(len(names));self.reset()
    def reset(self):
        self.data.qpos[self.qa]=self.default;self.data.qvel[self.va]=0
        self.reset_feedback()
        mujoco.mj_forward(self.model,self.data)
    def reset_feedback(self):
        if self.kind=='h1':self.actor.reset_memory()
        self.last[:]=0;self.target=self.default.copy();self.velocity_target[:]=0;self.history=deque(maxlen=6)
    def observation(self,t,command=(.3,0,0)):
        d=self.data;quat=d.qpos[self.root_q+np.array([4,5,6,3])]
        gravity=Rotation.from_quat(quat).inv().apply([0,0,-1])
        omega=d.qvel[self.root_v+3:self.root_v+6]*.25
        joints=d.qpos[self.qa]-self.default;velocity=d.qvel[self.va]*.05
        joints[self.wheels]=0
        if self.kind=='h1':
            phase=2*np.pi*(t%.8)/.8
            obs=np.r_[omega,gravity,np.asarray(command)*[2,2,.25],joints,velocity,self.last,np.sin(phase),np.cos(phase)]
        elif self.kind in ('go2_him','lite3'):
            obs=np.r_[np.asarray(command)*self.config['commands_scale'],omega,gravity,joints,velocity,self.last]
            if not self.history:
                for _ in range(6):self.history.append(obs.copy())
            else:self.history.appendleft(obs.copy())
            obs=np.concatenate(self.history)
        else:obs=np.r_[omega,gravity,np.asarray(command)*self.config['commands_scale'],joints,velocity,self.last]
        return np.clip(obs,-100,100).astype(np.float32)
    def prepare(self,t,command=(.3,0,0)):
        obs=self.observation(t,command)
        with self.torch.inference_mode():
            action=self.actor(self.torch.from_numpy(obs[None])).numpy().reshape(-1)
        self.accept(action)
    def accept(self,action):
        if action.shape!=self.last.shape or not np.isfinite(action).all():raise ValueError('Invalid CPU NPC action')
        self.last=np.clip(action,-100,100);self.target=self.default+self.last*self.scale
        self.velocity_target[:]=0
        if len(self.wheels):self.velocity_target[self.wheels]=self.last[self.wheels]*self.scale[self.wheels]
        self.target[self.wheels]=self.default[self.wheels]
    def apply(self):
        d=self.data;torque=self.kp*(self.target-d.qpos[self.qa])+self.kd*(self.velocity_target-d.qvel[self.va])
        d.ctrl[self.aids]=np.clip(torque,-self.effort,self.effort)/self.gear


@lru_cache(maxsize=16)
def load_actor(kind):
    """Pinned feed-forward actors share weights, never histories or actions."""
    import torch
    return torch.jit.load(str(ROOT/kind/'policy.pt'),map_location='cpu').eval()


def prepare_batch(requests,t):
    """Independent observations, one CPU network call per distinct actor."""
    groups={}
    for controller,command in requests:
        if controller.kind=='h1':
            controller.prepare(t,command)
            continue
        groups.setdefault(controller.kind,[]).append((controller,controller.observation(t,command)))
    for rows in groups.values():
        first=rows[0][0];inputs=np.stack([obs for _,obs in rows])
        with first.torch.inference_mode():
            actions=first.actor(first.torch.from_numpy(inputs)).numpy()
        if actions.shape!=(len(rows),len(first.last)) or not np.isfinite(actions).all():
            raise ValueError('Invalid batched NPC actions')
        for (controller,_),action in zip(rows,actions):controller.accept(action.copy())


class CpuPolicyGroup:
    """Vectorized PD; identical joints, gains, limits and actuator mapping."""
    def __init__(self,controllers):
        self.controllers=list(controllers)
        self.data=self.controllers[0].data
        for controller in self.controllers:
            if controller.data is not self.data:raise ValueError('PD group requires shared data')
        for key in ('qa','va','aids','kp','kd','effort','gear'):
            setattr(self,key,np.concatenate([getattr(c,key) for c in self.controllers]))
        if len(np.unique(self.aids))!=len(self.aids):raise ValueError('Overlapping NPC actuators')
        self.sync()
    def sync(self,active=None):
        if active is None:active=[True]*len(self.controllers)
        self.target=np.concatenate([c.target for c in self.controllers])
        self.velocity_target=np.concatenate([c.velocity_target if enabled else np.zeros_like(c.last) for c,enabled in zip(self.controllers,active)])
        self.active_kp=np.concatenate([c.kp if enabled else np.zeros_like(c.kp) for c,enabled in zip(self.controllers,active)])
    def apply(self):
        d=self.data
        torque=self.active_kp*(self.target-d.qpos[self.qa])+self.kd*(self.velocity_target-d.qvel[self.va])
        d.ctrl[self.aids]=np.clip(torque,-self.effort,self.effort)/self.gear
