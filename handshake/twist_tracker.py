"""TWIST2 released ONNX and its upstream MuJoCo observation/PD contract.

Source: amazon-far/TWIST2 b06178f19a22f2138cbd31f60c6d494bc263f67d,
deploy_real/server_low_level_g1_sim.py and server_motion_lib.py.
Only local simulation, no Redis service or robot interface imported.
"""
from collections import deque
from pathlib import Path
import time,xml.etree.ElementTree as ET
import mujoco,numpy as np,onnxruntime as ort
from scipy.spatial.transform import Rotation
from .scene_style import floor_and_sky


class TwistTracker:
    def __init__(self,repo=Path('/home/al/Github/TWIST2'),checkpoint='twist2_1017_20k.onnx'):
        xml=repo/'assets/g1/g1_sim2sim_29dof.xml'
        root=ET.fromstring(floor_and_sky(xml.read_text()))
        root.find('compiler').set('meshdir',str(xml.parent/'meshes'))
        self.model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        self.model.opt.timestep=.001;self.data=mujoco.MjData(self.model)
        self.default=np.array([-.2,0,0,.4,-.2,0]*2+[0,0,0]+[0,.4,0,1.2,0,0,0]+[0,-.4,0,1.2,0,0,0],float)
        self.kp=np.array([100,100,100,150,40,40]*2+[150,150,150]+[40,40,40,40,4,4,4]*2,float)
        self.kd=np.array([2,2,2,4,2,2]*2+[4,4,4]+[5,5,5,5,.2,.2,.2]*2,float)
        self.torque_limits=self.kp.copy()  # Exactly the released simulator configuration.
        self.dt=.01;self.steps=np.array([0]);self.frames=0;self.ready=False;self.fallen=False;self.low_time=0.
        self.timings=deque(maxlen=100);self.history=deque(maxlen=10);self.last_action=np.zeros(29)
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.policy_path=repo/'assets/ckpts'/checkpoint
        self.session=ort.InferenceSession(str(self.policy_path),sess_options=opts,providers=['CPUExecutionProvider'])
        self.input_name=self.session.get_inputs()[0].name
        if self.session.get_inputs()[0].shape[-1]!=1432:raise ValueError('Unexpected TWIST2 observation contract')
        self.reset(np.r_[[0,0,.793,1,0,0,0],self.default]);self.ready=False
    def reset(self,q):
        mujoco.mj_resetData(self.model,self.data);self.data.qpos[:]=q;mujoco.mj_forward(self.model,self.data)
        self.history.clear();self.history.extend(np.zeros(127) for _ in range(10))
        self.last_action=np.zeros(29);self.origin=q[:2].copy();self.ready=True;self.fallen=False;self.low_time=0.
    def step(self,buffer,t):
        target,_=buffer.at(t)
        if not self.ready:self.reset(target)
        ts=np.array([s[0] for s in buffer.samples]);j=int(np.clip(np.searchsorted(ts,t,side='right'),1,len(ts)-1))
        t0,q0=buffer.samples[j-1];t1,q1=buffer.samples[j]
        r=Rotation.from_quat(target[[4,5,6,3]])
        linear=r.inv().apply((q1[:3]-q0[:3])/(t1-t0))
        r0=Rotation.from_quat(q0[[4,5,6,3]]);r1=Rotation.from_quat(q1[[4,5,6,3]])
        omega=r.inv().apply((r1*r0.inv()).as_rotvec()/(t1-t0))
        mimic=np.r_[linear[:2],target[2],r.as_euler('xyz')[:2],omega[2],target[7:]]
        current_r=Rotation.from_quat(self.data.qpos[[4,5,6,3]])
        v=self.data.qvel[6:].copy();v[[4,5,10,11]]=0
        proprio=np.r_[self.data.qvel[3:6]*.25,current_r.as_euler('xyz')[:2],
                      self.data.qpos[7:]-self.default,v*.05,self.last_action]
        current=np.r_[mimic,proprio]
        obs=np.r_[current,np.asarray(self.history).reshape(-1),mimic].astype(np.float32)[None]
        self.history.append(current)
        tick=time.perf_counter();action=self.session.run(None,{self.input_name:obs})[0].reshape(29)
        self.timings.append(1000*(time.perf_counter()-tick))
        if not np.isfinite(action).all():raise FloatingPointError('TWIST2 nonfinite action')
        self.last_action=action.copy();pd_target=np.clip(action,-10,10)*.5+self.default
        for _ in range(10):
            self.data.ctrl[:]=np.clip((pd_target-self.data.qpos[7:])*self.kp-self.data.qvel[6:]*self.kd,
                                     -self.torque_limits,self.torque_limits)
            mujoco.mj_step(self.model,self.data)
        if not np.isfinite(self.data.qpos).all():raise FloatingPointError('Nonfinite physical state')
        low=self.data.qpos[2]<.35 and self.data.xpos[self.model.body('torso_link').id,2]<.30
        self.low_time=self.low_time+self.dt if low else 0.;self.fallen=self.low_time>=.5;self.frames+=1
