"""Simulation-only 60D Go2 backflip actor, CPU inference, physical torques.

Contract: Robot-Nav/GO2_backflip, revision 954aa61, mujoco/go2/play_onnx.py.
No pose playback or external root forces. Phase retriggers do not reset physics.
"""
from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .ort_runtime import session
from .npc_policies import MODELS
from .prepare_npc_policies import ROOT

REVISION='954aa61ceb62c515689677f44a21e32109f6b62d'
POLICY_HASH='01ed2b209cea10ad002aed462407cf864602326d52811a3ddd82da784cca1f32'
NAMES=tuple(f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf'))
DEFAULT=np.array([0,.8,-1.5]*2+[0,1.,-1.5]*2,float)


def robot_xml():
    root=ET.parse(ROOT/'go2_backflip/source.xml').getroot()
    root.find('compiler').attrib.pop('meshdir',None)
    for mesh in root.findall('asset/mesh'):mesh.set('file',str(MODELS/'go2/assets'/mesh.get('file')))
    for el in root.findall('keyframe'):root.remove(el)
    return root


class BackflipPolicy:
    def __init__(self,model,data,prefix=''):
        self.model=model;self.data=data;self.prefix=prefix
        path=ROOT/'go2_backflip/policy.onnx'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=POLICY_HASH:raise ValueError('Unexpected backflip policy hash')
        self.actor=session(path,'cpu',threads=1);self.input=self.actor.get_inputs()[0].name
        if self.actor.get_inputs()[0].shape[-1]!=60:raise ValueError('Backflip requires the 60D actor')
        self.body=model.body(prefix+'base').id;free=int(model.body_jntadr[self.body]);self.root_q=int(model.jnt_qposadr[free]);self.root_v=int(model.jnt_dofadr[free])
        joints=[model.joint(prefix+n).id for n in NAMES]
        self.qa=model.jnt_qposadr[joints];self.va=model.jnt_dofadr[joints]
        self.aids=np.array([int(np.flatnonzero(model.actuator_trnid[:,0]==j).item()) for j in joints])
        self.gear=model.actuator_gear[self.aids,0]
        model.dof_damping[self.va]=0;model.dof_frictionloss[self.va]=0;model.dof_armature[self.va]=0
        own=model.body_rootid[model.geom_bodyid]==self.body
        collision=own&((model.geom_contype!=0)|(model.geom_conaffinity!=0))
        model.geom_friction[collision]=[1,0,0]
        self.reset()
    def reset(self):
        self.current=np.zeros(12);self.previous=np.zeros(12);self.applied=np.zeros(12);self.slew=np.zeros(12)
        self.phase=0.;self.started=None;self.attempts=0;self.pitch_integral=0.;self.apex=0.;self.completed=[]
    def ready(self):
        rot=self.data.xmat[self.body].reshape(3,3)
        tilt=np.arccos(np.clip(rot[2,2],-1,1))
        return bool(tilt<.25 and self.data.qpos[self.root_q+2]>.22 and np.max(np.abs(self.data.qvel[self.va]))<2.)
    def trigger(self,t):
        if not self.ready():return False
        if self.started is not None:self.completed.append(self.attempt_result())
        self.current[:]=0;self.previous[:]=0;self.applied[:]=0;self.slew[:]=0
        self.phase=0.;self.started=t;self.attempts+=1;self.pitch_integral=0.;self.apex=0.
        return True
    def prepare(self,t):
        self.phase=min(max(t-self.started,0),2.) if self.started is not None else 0.
        angle=np.pi*self.phase/2
        phase=[np.sin(angle),np.cos(angle),np.sin(angle/2),np.cos(angle/2),np.sin(angle/4),np.cos(angle/4)]
        gravity=self.data.xmat[self.body].reshape(3,3).T@np.array([0,0,-1.])
        obs=np.r_[self.data.qvel[self.root_v+3:self.root_v+6]*.25,gravity,self.data.qpos[self.qa]-DEFAULT,self.data.qvel[self.va]*.05,self.current,self.previous,phase]
        action=self.actor.run(None,{self.input:np.clip(obs,-100,100).astype(np.float32)[None]})[0].reshape(12)
        if not np.isfinite(action).all():raise FloatingPointError('Nonfinite backflip action')
        self.applied=self.current.copy();self.previous=self.current.copy();self.current=np.clip(action,-100,100)
    def apply(self):
        dt=self.model.opt.timestep
        self.slew+=np.clip(self.applied-self.slew,-13.5*dt/.5,13.5*dt/.5)
        dq=self.data.qvel[self.va];torque=40*(DEFAULT+.5*self.slew-self.data.qpos[self.qa])-dq
        fraction=np.where(np.abs(dq)<13.5,1.,np.clip((30-np.abs(dq))/(30-13.5),0,1))
        limit=np.where(dq*torque>0,20.2,23.4)*fraction
        self.data.ctrl[self.aids]=np.clip(torque,-limit,limit)/self.gear
        if self.started is not None:
            self.pitch_integral+=float(self.data.qvel[self.root_v+4])*dt
            self.apex=max(self.apex,float(self.data.qpos[self.root_q+2]))
    def attempt_result(self):
        return dict(attempt=self.attempts,success=self.success(),pitch_integral=self.pitch_integral,apex=self.apex)
    def success(self):
        return bool(self.phase>=2 and abs(self.pitch_integral)>5.8 and self.apex>.45 and self.ready())
