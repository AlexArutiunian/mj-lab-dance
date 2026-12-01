"""Simulation adapter for released SONIC low-latency ONNX, G1 encoder mode.

Observation ordering, joint maps, gains and scales follow NVIDIA's deployment
source at 1e1ec4f5f27e6c3e03048f693bd7c60cce04afda. This is an experimental
Python host; it is not a claim of equivalence with the native C++ deployment.
"""
from collections import deque
from pathlib import Path
import time,xml.etree.ElementTree as ET
import mujoco,numpy as np,onnxruntime as ort,yaml
from scipy.spatial.transform import Rotation
from .scene_style import floor_and_sky

ISAAC_TO_MJ=np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28])
ENCODER_DIMS=[4,290,290,60,6,120,120,9,12,288,24,24]


class SonicTracker:
    def __init__(self,repo=Path('/home/al/Github/GR00T-WholeBodyControl'),inspire=False,device='cpu',scene=None,second_house=False,physics_dt=.001,district=False,crowd=False,desktop_players=0):
        self.repo=repo;self.bundle=Path('/home/al/.cache/g1-policies/sonic-low-latency/low_latency')
        spec=yaml.safe_load((self.bundle/'observation_config.yaml').read_text())
        expected=['encoder_mode_4','motion_joint_positions_10frame_step1','motion_joint_velocities_10frame_step1',
                  'motion_anchor_orientation_10frame_step1','motion_anchor_orientation',
                  'motion_joint_positions_lowerbody_10frame_step1','motion_joint_velocities_lowerbody_10frame_step1',
                  'vr_3point_local_target','vr_3point_local_orn_target','smpl_joints_4frame_step1',
                  'smpl_anchor_orientation_4frame_step1','motion_joint_positions_wrists_4frame_step1']
        assert [x['name'] for x in spec['encoder']['encoder_observations'] if x['enabled']]==expected
        assert sum(ENCODER_DIMS)==1247
        xml=repo/'gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml'
        root=ET.fromstring(xml.read_text());root.find('compiler').set('meshdir',str((xml.parent/'../meshes/g1').resolve()))
        world=root.find('worldbody')
        if not any(g.get('type')=='plane' for w in root.findall('worldbody') for g in w.findall('geom')):
            ET.SubElement(world,'geom',name='floor',type='plane',size='0 0 .05')
        ET.SubElement(world,'light',pos='2 0 5',dir='0 0 -1',directional='true')
        body_names=[j.get('name') for j in root.findall('.//joint') if j.get('name') and j.get('type')!='free']
        assert len(body_names)==29
        self.inspire=inspire
        from .inspire_retarget import FINGER_NAMES
        if inspire:
            from .inspire_model import attach_inspire_hands
            attach_inspire_hands(root)
            contact=root.find('contact')
            if contact is None:contact=ET.SubElement(root,'contact')
            for side in ['L','R']:
                # URDF shells overlap within a hand. Exclude only those named
                # body pairs; retain left/right and external hand contacts.
                bodies=[body for body in root.findall('.//body') if body.get('name','').startswith(side+'_')]
                for body in bodies:
                    for geom in body.findall('geom'):
                        if geom.get('contype')=='0':continue
                        geom.set('contype','1');geom.set('conaffinity','1')
                for i,first in enumerate(bodies):
                    for second in bodies[i+1:]:
                        ET.SubElement(contact,'exclude',body1=first.get('name'),body2=second.get('name'))
            for name in FINGER_NAMES:
                ET.SubElement(root.find('actuator'),'position',name='finger_'+name,joint=name,
                              kp='3',kv='.12',forcerange='-1 1',forcelimited='true')
        model_xml=floor_and_sky(ET.tostring(root,encoding='unicode'))
        self.world_info=None
        if scene is None:self.model=mujoco.MjModel.from_xml_string(model_xml)
        else:
            from .world_scene import compose_world
            self.model,self.world_info=compose_world(model_xml,scene,second_house,district=district,crowd=crowd,desktop_players=desktop_players)

        self.body_q=np.array([self.model.joint(n).qposadr[0] for n in body_names])
        self.body_v=np.array([self.model.joint(n).dofadr[0] for n in body_names])
        self.body_a=np.array([self.model.actuator(n).id for n in body_names])
        self.finger_a=np.array([self.model.actuator('finger_'+n).id for n in FINGER_NAMES]) if inspire else np.array([],int)
        self.finger_ranges=np.array([self.model.jnt_range[self.model.joint(n).id] for n in FINGER_NAMES]) if inspire else None
        if inspire:
            self.model.dof_armature[[self.model.joint(n).dofadr[0] for n in FINGER_NAMES]]=.001
        self.finger_target=np.zeros(24)
        if not .001<=physics_dt<=.005 or abs(.02/physics_dt-round(.02/physics_dt))>1e-8:
            raise ValueError('Physics dt must divide 20ms and be between 1 and 5ms')
        self.model.opt.timestep=physics_dt;self.physics_substeps=round(.02/physics_dt)
        self.data=mujoco.MjData(self.model)
        self.default=np.array([-.312,0,0,.669,-.363,0]*2+[0,0,0]+[.2,.2,0,.6,0,0,0]+[.2,-.2,0,.6,0,0,0],float)
        arm=np.array([.025101925,.025101925,.010177520,.025101925,.003609725,.003609725]*2+
                     [.010177520,.003609725,.003609725]+[.003609725]*5+[.00425]*2+[.003609725]*5+[.00425]*2)
        self.effort=np.array([139,139,88,139,50,50]*2+[88,50,50]+[25]*5+[5]*2+[25]*5+[5]*2,float)
        # Action scale uses the base stiffness, while ankle/waist PD gains are doubled.
        base=arm*(20*np.pi)**2;self.scale=.25*np.array([139,139,88,139,25,25]*2+[88,25,25]+[25]*5+[5]*2+[25]*5+[5]*2)/base
        self.kp=base.copy();self.kd=4*arm*20*np.pi
        self.kp[[4,5,10,11,13,14]]*=2;self.kd[[4,5,10,11,13,14]]*=2
        self.model.dof_armature[self.body_v]=arm
        self.model.dof_armature[self.body_v[[4,5,10,11,13,14]]]*=2
        self.dt=.02;self.steps=np.arange(10);self.frames=0;self.timings=deque(maxlen=100)
        from .ort_runtime import session
        self.device=device
        self.encoder=session(self.bundle/'model_encoder.onnx',device)
        self.decoder=session(self.bundle/'model_decoder.onnx',device)
        assert self.encoder.get_inputs()[0].shape[-1]==1247 and self.decoder.get_inputs()[0].shape[-1]==994
        self.reset(np.r_[[0,0,.78,1,0,0,0],self.default]);self.ready=False
    def reset(self,q):
        mujoco.mj_resetData(self.model,self.data);self.data.qpos[:7]=q[:7];self.data.qpos[self.body_q]=q[7:36]
        mujoco.mj_forward(self.model,self.data)
        self._reset_feedback(q)
        if getattr(self,"crowd",None) is not None:self.crowd.reset()
        if getattr(self,"players",None) is not None:self.players.reset()
    def _reset_feedback(self,q):
        self.finger_target=np.zeros(24)
        self.last_action=np.zeros(29);self.history=deque(maxlen=10)
        for _ in range(10):self.history.append((np.zeros(3),np.zeros(29),np.zeros(29),np.zeros(29),np.array([0,0,-1.])))
        self.ready=True;self.fallen=False;self.low_time=0.;self.origin=q[:2].copy()
    def reset_robot(self,q):
        """Reset only the robot; preserve every other body's qpos/qvel and time."""
        root=self.model.body('pelvis').id
        bodies=self.model.body_rootid==root
        dofs=bodies[self.model.dof_bodyid]
        self.data.qpos[:7]=q[:7];self.data.qpos[self.body_q]=q[7:36]
        if self.inspire:
            from .inspire_retarget import FINGER_NAMES
            for name in FINGER_NAMES:self.data.qpos[self.model.joint(name).qposadr[0]]=0
            self.data.ctrl[self.finger_a]=0
        self.data.qvel[dofs]=0;self.data.qacc[dofs]=0
        self.data.qacc_warmstart[dofs]=0;self.data.qfrc_applied[dofs]=0
        self.data.xfrc_applied[bodies]=0;self.data.ctrl[self.body_a]=0
        self._reset_feedback(q);mujoco.mj_forward(self.model,self.data)

    def set_fingers(self,target):
        target=np.asarray(target,float)
        if target.shape!=(24,) or not np.isfinite(target).all():raise ValueError('Expected 24 finite Inspire joint targets')
        if self.inspire:self.finger_target=np.clip(target,self.finger_ranges[:,0],self.finger_ranges[:,1])
    def compute_control(self,buffer,t,infer=True):
        root_q=getattr(self,'root_q',0);root_v=getattr(self,'root_v',0)
        actual=Rotation.from_quat(self.data.qpos[root_q+np.array([4,5,6,3])])
        feedback=(self.data.qvel[root_v+3:root_v+6].copy(),(self.data.qpos[self.body_q]-self.default)[ISAAC_TO_MJ],
                  self.data.qvel[self.body_v][ISAAC_TO_MJ].copy(),self.last_action.copy(),actual.inv().apply([0,0,-1.]))
        if not self.ready:
            # Reprime controller observations from the current physical state.
            # Only explicit reset()/reset_robot() may initialize or move bodies.
            self.history=deque((tuple(v.copy() for v in feedback) for _ in range(10)),maxlen=10)
            self.ready=True
        self.history.append(feedback)
        if not infer:return self.default+self.last_action[np.argsort(ISAAC_TO_MJ)]*self.scale
        times=t+self.steps*self.dt
        if hasattr(buffer,'at_many'):qs,vs=buffer.at_many(times)
        else:
            samples=[buffer.at(at) for at in times];qs=np.array([q for q,_ in samples]);vs=np.array([v for _,v in samples])
        poses=qs[:,7:][:,ISAAC_TO_MJ];velocities=vs[:,ISAAC_TO_MJ]
        orientations=(actual.inv()*Rotation.from_quat(qs[:,[4,5,6,3]])).as_matrix()[:,:,:2].reshape(len(times),6)
        enc=np.zeros(1247,np.float32)
        enc[4:294]=np.asarray(poses).reshape(-1);enc[294:584]=np.asarray(velocities).reshape(-1)
        enc[584:644]=np.asarray(orientations).reshape(-1)  # encoder mode 0, unused modes zero-filled.
        hist=[np.stack([row[k] for row in self.history]).reshape(-1) for k in range(5)]
        tick=time.perf_counter();token=self.encoder.run(None,{'obs_dict':enc[None]})[0]
        dec=np.r_[token.reshape(-1),*hist].astype(np.float32)[None]
        action=self.decoder.run(None,{'obs_dict':dec})[0].reshape(29)
        self.timings.append(1000*(time.perf_counter()-tick))
        if not np.isfinite(action).all():raise FloatingPointError('SONIC nonfinite action')
        self.last_action=action.copy();pd_target=self.default+action[np.argsort(ISAAC_TO_MJ)]*self.scale
        return pd_target

    def step(self,buffer,t):
        begin=time.perf_counter()
        pd_target=self.compute_control(buffer,t)
        after_hero=time.perf_counter()
        self._advance_physics(pd_target,begin,after_hero)

    def step_hold(self):
        """Keep the shared world alive if only the Quest reference is absent.

        Retain the last bounded hero motor target, not its pose in space.
        Desktop input and all contacts continue through the same physics owner.
        Global pause never calls this method.
        """
        begin=time.perf_counter()
        target=self.default+self.last_action[np.argsort(ISAAC_TO_MJ)]*self.scale
        self._advance_physics(target,begin,begin)

    def _advance_physics(self,pd_target,begin,after_hero):
        if getattr(self,"crowd",None) is not None:self.crowd.prepare(self.data.time)
        if getattr(self,"players",None) is not None:self.players.prepare(self.data.time)
        after_crowd=time.perf_counter()
        for _ in range(self.physics_substeps):
            self.data.ctrl[self.body_a]=np.clip((pd_target-self.data.qpos[self.body_q])*self.kp-self.data.qvel[self.body_v]*self.kd,-self.effort,self.effort)
            if self.inspire:self.data.ctrl[self.finger_a]=self.finger_target
            if getattr(self,"crowd",None) is not None:self.crowd.apply()
            if getattr(self,"players",None) is not None:self.players.apply()
            mujoco.mj_step(self.model,self.data)
            if getattr(self,"crowd",None) is not None:self.crowd.boxing.contacts()
        if not hasattr(self,'stage_timings'):self.stage_timings=deque(maxlen=100)
        self.stage_timings.append(np.array([after_hero-begin,after_crowd-after_hero,time.perf_counter()-after_crowd])*1000)
        if not np.isfinite(self.data.qpos).all():raise FloatingPointError('SONIC nonfinite state')
        low=self.data.qpos[2]<.35 and self.data.xpos[self.model.body('torso_link').id,2]<.30
        self.low_time=self.low_time+self.dt if low else 0.;self.fallen=self.low_time>=.5;self.frames+=1
