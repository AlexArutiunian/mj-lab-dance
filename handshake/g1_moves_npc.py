"""Physical G1 Moves controllers; source contract from the pinned standalone runner."""
from collections import deque
from functools import lru_cache
import os,re,time
import xml.etree.ElementTree as ET
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from .prepare_g1_moves import ROOT,verify
from .ort_runtime import session

CLIPS={'J_Dance20_DWG':('dance',937),'J_ShortDance13_SingleLadies':('dance',841),
       'J_ShortDance14_Disco':('dance',857),'M_ShortMove14':('karate',392),'M_ShortMove15':('karate',407)}
ROWS=(('moves_dancer_a','J_Dance20_DWG',(-18.,20.),0.),
      ('moves_dancer_b','J_ShortDance14_Disco',(-14.,24.),np.pi),
      ('moves_karate','M_ShortMove14',(-16.,37.),0.))
EE=('left_ankle_roll_link','right_ankle_roll_link','left_wrist_yaw_link','right_wrist_yaw_link')


def enabled():return os.environ.get('G1_MOVES_NPCS','0')=='1'


def selected_rows():
    rows=[]
    for i,(name,clip,xy,yaw) in enumerate(ROWS):
        clip=os.environ.get(('G1_MOVES_DANCE_A','G1_MOVES_DANCE_B','G1_MOVES_KARATE')[i],clip)
        if clip not in CLIPS or CLIPS[clip][0]!=('karate' if i==2 else 'dance'):raise ValueError('Invalid G1 Moves selection: '+clip)
        rows.append((name,clip,xy,yaw))
    return tuple(rows)


@lru_cache(maxsize=5)
def policy(clip):return Policy(clip)


class Policy:
    def __init__(self,clip):
        category,self.frames=CLIPS[clip];self.clip=clip
        self.net=session(verify(f'{category}/{clip}/policy/{clip}.onnx'),'cpu')
        meta=self.net.get_modelmeta().custom_metadata_map
        self.joints=meta['joint_names'].split(',');self.bodies=meta['body_names'].split(',')
        for name,key in [('default','default_joint_pos'),('scale','action_scale'),('kp','joint_stiffness'),('kd','joint_damping')]:
            setattr(self,name,np.array([float(x) for x in meta[key].split(',')]))
        self.obs_names=meta['observation_names'].split(',');self.anchor=meta['anchor_body_name'];self.anchor_idx=self.bodies.index(self.anchor)
        self.dim=int(next(i for i in self.net.get_inputs() if i.name=='obs').shape[1])
        if self.dim not in (154,160) or len(self.joints)!=29:raise ValueError('G1 Moves contract')
        zeros=np.zeros((1,self.dim),np.float32);samples=[]
        for i in range(self.frames):
            out=self.net.run(None,{'obs':zeros,'time_step':np.array([[i]],np.float32)})
            samples.append(tuple(np.asarray(x[0],float) for x in out[1:5]))
        self.q,self.v,self.pos,self.quat=[np.stack([f[k] for f in samples]) for k in range(4)]
        if not all(np.isfinite(x).all() for x in (self.q,self.v,self.pos,self.quat)):raise ValueError('G1 Moves reference nonfinite')
        final=self.net.run(None,{'obs':zeros,'time_step':np.array([[self.frames+1]],np.float32)})
        if not all(np.array_equal(a,b[0]) for a,b in zip(samples[-1],final[1:5])):raise ValueError('G1 Moves reference length changed')


def effort(joint):
    for pattern,value in [(r'.*_wrist_(pitch|yaw)_joint',5.),(r'.*_(hip_roll|knee)_joint',139.),
        (r'.*_(hip_pitch|hip_yaw)_joint|waist_yaw_joint',88.),(r'.*_ankle_(pitch|roll)_joint|waist_(pitch|roll)_joint',50.),
        (r'.*_(shoulder_\w+|elbow|wrist_roll)_joint',25.)]:
        if re.fullmatch(pattern,joint):return value
    raise ValueError('Unknown G1 effort '+joint)


def robot_spec(p):
    root=ET.parse(verify('model/xmls/g1.xml')).getroot()
    root.find('compiler').set('meshdir',str(ROOT/'model/xmls/assets'))
    for mesh in root.findall('asset/mesh'):mesh.set('file',str(verify('model/xmls/assets/'+mesh.get('file'))))
    s=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    for g in s.geoms:
        if g.name.endswith('_collision'):
            g.contype=1;g.conaffinity=1;g.group=0
            if re.fullmatch(r'(left|right)_foot[1-7]_collision',g.name):g.condim=3;g.priority=1;g.friction[0]=.6
            else:g.condim=1
        else:g.contype=0;g.conaffinity=0;g.group=1
    for a in list(s.actuators):s.delete(a)
    joints={j.name:j for j in s.joints}
    for name,kp,kd in zip(p.joints,p.kp,p.kd):
        j=joints[name];j.armature=kp/(10*2*np.pi)**2;j.actfrclimited=mujoco.mjtLimited.mjLIMITED_TRUE;j.actfrcrange=[-effort(name),effort(name)]
        a=s.add_actuator(name=name,target=name,trntype=mujoco.mjtTrn.mjTRN_JOINT);a.set_to_position(kp=kp,kv=kd)
        a.forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE;a.forcerange=[-effort(name),effort(name)]
    return s


def attach(spec,rows=None):
    if rows is None:rows=selected_rows()
    metadata=[]
    for name,clip,xy,yaw in rows:
        child=robot_spec(policy(clip));frame=spec.worldbody.add_frame(name=name+'_frame',pos=[*xy,0],quat=[np.cos(yaw/2),0,0,np.sin(yaw/2)])
        spec.attach(child,prefix='npc_'+name+'_',frame=frame)
        metadata.append(dict(name=name,role='moves',robot='g1_moves',xy=xy,physical=True,policy_device='cpu',clip=clip))
    return metadata


class Controller:
    def __init__(self,model,data,name,clip,xy,yaw):
        self.m=model;self.d=data;self.name=name;self.clip=clip;self.p=policy(clip);self.xy=xy;self.yaw=yaw;p='npc_'+name+'_'
        self.qa=np.array([model.joint(p+n).qposadr[0] for n in self.p.joints]);self.va=np.array([model.joint(p+n).dofadr[0] for n in self.p.joints])
        self.aa=np.array([model.actuator(p+n).id for n in self.p.joints])
        if not np.array_equal(model.actuator_trnid[self.aa,0],[model.joint(p+n).id for n in self.p.joints]):raise ValueError('G1 Moves actuator map')
        root=model.joint(p+'floating_base_joint');self.root_q=int(root.qposadr[0]);self.root_v=int(root.dofadr[0])
        self.anchor=model.body(p+self.p.anchor).id;self.ee=[model.body(p+n).id for n in EE];self.eei=[self.p.bodies.index(n) for n in EE]
        self.lin=int(model.sensor(p+'imu_lin_vel').adr[0]);self.ang=int(model.sensor(p+'imu_ang_vel').adr[0])
        self.last=np.zeros(29);self.target=self.p.default.copy();self.timings=deque(maxlen=500)
        root_idx=self.p.bodies.index('pelvis');self.ri=root_idx
        source=Rotation.from_quat(self.p.quat[0,root_idx,[1,2,3,0]])
        self.rotation=Rotation.from_euler('z',yaw-source.as_euler('xyz')[2])
        origin=self.p.pos[0,root_idx].copy();origin[2]=0
        self.offset=np.r_[*xy,0]-self.rotation.apply(origin)
        self.failed=False;self.fallen=False;self.low_time=0.;self.reason='';self.cycles=0;self.frame=0;self.start=0.
    def reset(self):
        p=self.p;d=self.d;root=self.root_q
        d.qpos[root:root+3]=self.rotation.apply(p.pos[0,self.ri])+self.offset
        d.qpos[root+3:root+7]=(self.rotation*Rotation.from_quat(p.quat[0,self.ri,[1,2,3,0]])).as_quat()[[3,0,1,2]]
        d.qpos[self.qa]=p.q[0];d.qvel[self.va]=p.v[0];d.qvel[self.root_v:self.root_v+6]=0
        self.last[:]=0;self.failed=False;self.fallen=False;self.low_time=0.;self.reason='';self.cycles=0;self.frame=0;self.start=float(d.time)
        self.target[:]=p.default;self.apply()
    def reference(self,frame):
        p=self.p
        return self.rotation.apply(p.pos[frame])+self.offset,(self.rotation*Rotation.from_quat(p.quat[frame][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
    def observation(self,frame):
        p=self.p;d=self.d;pos,quat=self.reference(frame)
        actual=Rotation.from_quat(d.xquat[self.anchor,[1,2,3,0]])
        desired=Rotation.from_quat(quat[p.anchor_idx,[1,2,3,0]])
        terms=dict(command=np.r_[p.q[frame],p.v[frame]],motion_anchor_pos_b=actual.inv().apply(pos[p.anchor_idx]-d.xpos[self.anchor]),
                   motion_anchor_ori_b=(actual.inv()*desired).as_matrix()[:,:2].reshape(-1),
                   base_lin_vel=d.sensordata[self.lin:self.lin+3],base_ang_vel=d.sensordata[self.ang:self.ang+3],
                   joint_pos=d.qpos[self.qa]-p.default,joint_vel=d.qvel[self.va],actions=self.last)
        obs=np.concatenate([terms[n] for n in p.obs_names]).astype(np.float32)
        if obs.shape!=(p.dim,) or not np.isfinite(obs).all():raise FloatingPointError('G1 Moves observation')
        return obs
    def prepare(self,t):
        low=self.d.qpos[self.root_q+2]<.35 and self.d.xpos[self.anchor,2]<.30
        self.low_time=self.low_time+.02 if low else 0.;self.fallen=self.low_time>=.5
        if self.failed:return
        index=max(0,int(round((t-self.start)/.02)));self.frame=index%self.p.frames;self.cycles=index//self.p.frames
        obs=self.observation(self.frame);begin=time.perf_counter()
        action=self.p.net.run(['actions'],{'obs':obs[None],'time_step':np.array([[self.frame]],np.float32)})[0][0]
        self.timings.append((time.perf_counter()-begin)*1000)
        if not np.isfinite(action).all():raise FloatingPointError('G1 Moves action')
        self.last[:]=action;self.target[:]=self.p.default+self.p.scale*action
        pos,quat=self.reference(self.frame);actual=Rotation.from_quat(self.d.xquat[self.anchor,[1,2,3,0]])
        desired=Rotation.from_quat(quat[self.p.anchor_idx,[1,2,3,0]])
        err_z=abs(self.d.xpos[self.anchor,2]-pos[self.p.anchor_idx,2])
        ori=np.linalg.norm(actual.inv().apply([0,0,-1])-desired.inv().apply([0,0,-1]))
        ee=max(abs(self.d.xpos[b,2]-pos[i,2]) for b,i in zip(self.ee,self.eei))
        if err_z>.25 or ori>.8 or ee>.25:self.failed=True;self.reason='tracking termination'
        if np.max(abs(self.d.qpos[self.root_q:self.root_q+2]-self.xy))>2.5:self.failed=True;self.reason='stage boundary'
    def apply(self):self.d.ctrl[self.aa]=self.target
    def status(self):
        return dict(name=self.name,robot='g1_moves',physical=True,policy_device='cpu',clip=self.clip,fallen=self.fallen,failed=self.failed,reason=self.reason,
                    cycles=self.cycles,xy=self.d.qpos[self.root_q:self.root_q+2].tolist(),
                    inference_p95_ms=float(np.percentile(self.timings,95)) if self.timings else None)


class MovesCrowd:
    def __init__(self,model,data,rows=None):
        self.rows=[Controller(model,data,*row) for row in (selected_rows() if rows is None else rows)]
        self.reset()
    def reset(self):
        for c in self.rows:c.reset()
        mujoco.mj_forward(self.rows[0].m,self.rows[0].d)
    def prepare(self,t):
        for c in self.rows:c.prepare(t)
    def apply(self):
        for c in self.rows:c.apply()
    def status(self):return [c.status() for c in self.rows]
