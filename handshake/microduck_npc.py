"""Optional physical Microduck NPCs, matching the pinned public Space contract.

Position actuators drive the original articulated model. Only explicit reset
writes initial qpos. No hidden recovery, external forces or kinematic playback.
"""
from collections import deque
from functools import lru_cache
import hashlib,json,os,time
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .prepare_microduck import ROOT,MODEL,POLICIES,EXPECTED
from .ort_runtime import session

JOINTS=('left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle',
        'neck_pitch','head_pitch','head_yaw','head_roll',
        'right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle')
DEFAULT=np.array([0,-.08726646259971647,-.457924,-.004940,.452984,
                  .3490658503988659,.3490658503988659,0,0,
                  0,.08726646259971647,.457924,.004940,-.452984])
ROWS=(('microduck_walker','walk',(-12.,54.),np.pi/2),
      ('microduck_sitstand','sitstand',(-18.,55.),-np.pi/2))
ROUTE=np.array([[-12.,54.],[-12.,57.],[-15.,57.],[-15.,54.]])


def enabled():return os.environ.get('G1_MICRODUCK','0')=='1'


def verify(name):
    p=ROOT/name
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=EXPECTED[name]['sha256']:
        raise ValueError('Microduck asset missing/hash mismatch. Run python -m handshake.prepare_microduck: '+name)
    return p


def robot_spec():
    root=ET.parse(verify(MODEL)).getroot()
    root.find('compiler').set('meshdir',str(ROOT/'app/public/robot/mjlab/meshes'))
    for mesh in root.findall('asset/mesh'):
        name='app/public/robot/mjlab/meshes/'+mesh.get('file')
        mesh.set('file',str(verify(name)))
    return mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))


def attach(spec,rows=ROWS):
    child=robot_spec();metadata=[]
    for name,kind,xy,yaw in rows:
        frame=spec.worldbody.add_frame(name=name+'_frame',pos=[*xy,0],quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)])
        spec.attach(child.copy(),prefix='npc_'+name+'_',frame=frame)
        metadata.append(dict(name=name,robot='microduck',xy=xy,physical=True,policy_device='cpu',skill=kind))
    return metadata


@lru_cache(maxsize=2)
def policy(kind):
    net=session(verify(POLICIES[kind]),'cpu')
    if net.get_inputs()[0].shape!=[1,61] or net.get_outputs()[0].shape!=[1,14]:raise ValueError('Microduck ONNX shapes')
    if net.get_modelmeta().custom_metadata_map['joint_names'].split(',')!=list(JOINTS):raise ValueError('Microduck joint order')
    return net


class Microduck:
    def __init__(self,model,data,name,kind):
        self.model=model;self.data=data;self.name=name;self.kind=kind;p='npc_'+name+'_'
        self.q=np.array([model.joint(p+n).qposadr[0] for n in JOINTS])
        self.v=np.array([model.joint(p+n).dofadr[0] for n in JOINTS])
        self.a=np.array([model.actuator(p+n).id for n in JOINTS])
        if not np.array_equal(model.actuator_trnid[self.a,0],[model.joint(p+n).id for n in JOINTS]):raise ValueError('Microduck actuator mapping')
        root=model.joint(p+'trunk_base_freejoint');self.root_q=int(root.qposadr[0]);self.root_v=int(root.dofadr[0])
        self.body=model.body(p+'trunk_base').id;self.gyro=int(model.sensor(p+'imu_ang_vel').adr[0])
        self.net=policy(kind);self.timings=deque(maxlen=500);self.last=np.zeros(14);self.target=DEFAULT.copy()
        self.failed=False;self.low_time=0.;self.waypoint=1;self.legs=0;self.command=np.zeros(13)
    def reset(self,xy,yaw):
        q=np.r_[*xy,.12,np.cos(yaw/2),0,0,np.sin(yaw/2)]
        self.data.qpos[self.root_q:self.root_q+7]=q;self.data.qpos[self.q]=DEFAULT
        self.data.qvel[self.root_v:self.root_v+6]=0;self.data.qvel[self.v]=0
        self.last[:]=0;self.target[:]=DEFAULT;self.command[:]=0;self.failed=False;self.low_time=0.;self.waypoint=1;self.legs=0
        self.apply()
    def observation(self,command):
        rot=Rotation.from_quat(self.data.xquat[self.body][[1,2,3,0]])
        return np.r_[self.data.sensordata[self.gyro:self.gyro+3],rot.inv().apply([0,0,-1.]),
                     self.data.qpos[self.q]-DEFAULT,self.data.qvel[self.v],self.last,command].astype(np.float32)
    def prepare(self,t,command=None):
        if self.failed:return
        if command is None:
            self.command[:]=0
            if self.kind=='walk':
                xy=self.data.qpos[self.root_q:self.root_q+2];delta=ROUTE[self.waypoint]-xy
                if np.linalg.norm(delta)<.25:self.waypoint=(self.waypoint+1)%len(ROUTE);self.legs+=1;delta=ROUTE[self.waypoint]-xy
                yaw=Rotation.from_quat(self.data.xquat[self.body][[1,2,3,0]]).as_euler('xyz')[2]
                error=np.arctan2(np.sin(np.arctan2(delta[1],delta[0])-yaw),np.cos(np.arctan2(delta[1],delta[0])-yaw))
                self.command[0]=.25 if abs(error)<.5 else 0.
                self.command[2]=np.clip(1.5*error,-.6,.6)
            else:self.command[0]=1. if 5<=t%18<11 else 0.
            command=self.command
        obs=self.observation(command)
        if not np.isfinite(obs).all():raise FloatingPointError('Nonfinite Microduck observation')
        begin=time.perf_counter();action=self.net.run(None,{self.net.get_inputs()[0].name:obs[None]})[0].reshape(14)
        self.timings.append((time.perf_counter()-begin)*1000)
        if not np.isfinite(action).all():raise FloatingPointError('Nonfinite Microduck action')
        self.last[:]=action;self.target[:]=DEFAULT+action
        gravity=obs[3:6]
        low=gravity[2]>-.4 or self.data.xpos[self.body,2]<.018
        self.low_time=self.low_time+.02 if low else 0.;self.failed=self.low_time>=.5
    def apply(self):self.data.ctrl[self.a]=self.target
    def status(self):
        return dict(name=self.name,robot='microduck',physical=True,policy_device='cpu',skill=self.kind,
                    fallen=self.failed,completed_legs=self.legs,xy=self.data.xpos[self.body,:2].tolist(),
                    inference_p95_ms=float(np.percentile(self.timings,95)) if self.timings else None)


class MicroduckCrowd:
    def __init__(self,model,data,rows=ROWS):
        self.rows=[Microduck(model,data,n,k) for n,k,xy,yaw in rows];self.homes=rows
        self.reset()
    def reset(self):
        for c,(_,_,xy,yaw) in zip(self.rows,self.homes):c.reset(xy,yaw)
        mujoco.mj_forward(self.rows[0].model,self.rows[0].data)
    def prepare(self,t):
        for c in self.rows:c.prepare(t,np.zeros(13) if getattr(self,'talk_target',None)==c.name else None)
    def apply(self):
        for c in self.rows:c.apply()
    def status(self):return [c.status() for c in self.rows]
