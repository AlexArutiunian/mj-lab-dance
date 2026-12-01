"""HUSKY motor controller for isolated tests and the optional living-world adapter.

Contract adapted from TeleHuman/humanoid_skateboarding d93833e, CC BY-NC 4.0.
Do not import the upstream sim module: it starts a global keyboard listener.
"""
from collections import deque
import mujoco,numpy as np
from .prepare_husky import verify,ROOT,FILES
from .ort_runtime import session

DEFAULT=np.array([0,0,0,.23,-.20,0,-.7,0,0,1.17,-.45,0,0,0,0,-.03,.45,-.21,1.32,-.7,-.845,.83,1.19])
SCALE=np.array([.5475,.3507,.5475,.3507,.4386,.4386]*2+[.5475,.4386,.4386]+[.4386]*8)
DIMS=(2,1,3,3,23,23,23,1)
STARTS=np.cumsum([0,*DIMS[:-1]])


def model(dt=.005):
    for name in FILES:verify(name)
    m=mujoco.MjModel.from_xml_path(str(verify('test_scene/mjlab_scene.xml')))
    m.opt.timestep=dt;m.opt.iterations=10;m.opt.ls_iterations=20;m.opt.ccd_iterations=50
    return m


class Husky:
    def __init__(self,m,d,brake='source',phase_rate=1.,prefix=''):
        if not np.isfinite(phase_rate) or not .1<=phase_rate<=1.5:raise ValueError('Invalid push cadence')
        self.phase_rate=phase_rate
        self.m=m;self.d=d;self.brake=brake;self.net=session(verify('ckpts/test.onnx'),'cpu')
        if self.net.get_inputs()[0].shape!=[1,395] or self.net.get_outputs()[0].shape!=[1,23]:raise ValueError('HUSKY ONNX contract')
        joints=[j for j in range(m.njnt) if m.joint(j).name.startswith(prefix+'robot/') and m.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
        if len(joints)!=23:raise ValueError('HUSKY joint count')
        self.qa=m.jnt_qposadr[joints];self.va=m.jnt_dofadr[joints]
        self.aa=np.array([m.actuator(m.joint(j).name).id for j in joints])
        if not np.array_equal(m.actuator_trnid[self.aa,0],joints):raise ValueError('HUSKY actuator mapping')
        if not prefix:np.testing.assert_array_equal(m.key_qpos[0,self.qa],DEFAULT)
        self.gyro=int(m.sensor(prefix+'robot/imu_ang_vel').adr[0]);self.robot=m.body(prefix+'robot/pelvis').id;self.board=m.body(prefix+'skateboard/skateboard_deck').id
        root=m.joint(prefix+'skateboard/floating_base_joint_skateboard');self.bq=int(root.qposadr[0]);self.bv=int(root.dofadr[0])
        self.rq=int(m.jnt_qposadr[next(j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE and m.joint(j).name.startswith(prefix+'robot/'))])
        self.wheels=[i for i in range(m.nu) if m.actuator(i).name.startswith(prefix+'skateboard/') and 'wheel_joint' in m.actuator(i).name]
        if np.any(m.actuator_gainprm[self.wheels,0]!=0):raise ValueError('Unexpected wheel propulsion')
        self.last=np.zeros(23);self.history=deque([np.zeros(79) for _ in range(5)],maxlen=5);self.phase=0.;self.target=DEFAULT.copy();self.phase_held=False;self.valid_history=0;self.last_observation=None
    def prepare(self,speed,heading,frame_yaw=0.):
        if not np.isfinite([speed,heading,frame_yaw]).all() or not (0<=speed<=1.5 and -np.pi/4<=heading<=np.pi/4):raise ValueError('Outside published HUSKY command bounds')
        if speed==0 and self.brake=='hold-zero':self.phase=0.
        elif speed==0 and self.brake=='hold-current':pass
        elif speed==0 and self.brake=='finish-cycle' and self.phase_held:pass
        else:
            self.phase=(self.phase+.02/6*self.phase_rate)%1.
            if speed==0 and self.brake=='finish-cycle' and self.phase<.02/6*self.phase_rate+1e-10:self.phase=0.;self.phase_held=True
        if speed>0:self.phase_held=False
        w,x,y,z=self.d.qpos[self.rq+3:self.rq+7]
        gravity=[2*(-z*x+w*y),-2*(z*y+w*x),1-2*(w*w+z*z)]
        yaw=np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z))
        row=np.r_[[2*speed,heading],yaw/np.pi,self.d.sensordata[self.gyro:self.gyro+3]*.25,gravity,
                  self.d.qpos[self.qa]-DEFAULT,self.d.qvel[self.va]*.05,self.last,self.phase]
        # Store angles in the inertial world, then express the complete history
        # in ONE common reference frame. Joint states and local gyro stay intact.
        # frame_yaw=0 is exactly the published fixed-world contract.
        row[1]=heading+frame_yaw
        self.history.append(row);self.valid_history=min(5,self.valid_history+1)
        history=np.array(self.history)
        if frame_yaw:
            h=history[-self.valid_history:]
            h[:,1]=(h[:,1]-frame_yaw+np.pi)%(2*np.pi)-np.pi
            h[:,2]=(h[:,2]*np.pi-frame_yaw+np.pi)%(2*np.pi)/np.pi-1
        obs=np.concatenate([history[:,a:a+n].ravel() for a,n in zip(STARTS,DIMS)]).astype(np.float32)
        self.last_observation=obs.copy()
        action=self.net.run(None,{'obs':obs[None]})[0][0]
        if not np.isfinite(action).all():raise FloatingPointError('HUSKY nonfinite action')
        self.last[:]=action;self.target[:]=DEFAULT+SCALE*action
    def apply(self):self.d.ctrl[self.aa]=self.target
