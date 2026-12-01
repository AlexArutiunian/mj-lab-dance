"""Neural SONIC planner references for simulation-only joystick navigation.

Planner input contract follows NVIDIA localmotion_kplanner_onnx.hpp and the
existing FURRY autonomous_legs adapter (Apache-2.0). No canned gait or root forces.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import os
import threading
from functools import lru_cache
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation,Slerp

PLANNER=Path.home()/'.cache/g1-policies/sonic-low-latency/planner_sonic.onnx'


class Plan:
    def __init__(self,start,poses):
        self.start=start;self.poses=np.asarray(poses,float)
        if self.poses.ndim!=2 or self.poses.shape[1]!=36 or not np.isfinite(self.poses).all():
            raise ValueError('Invalid neural planner trajectory')
        if len(self.poses)<4:raise ValueError('Planner needs its four context frames')
        self.times=np.arange(len(self.poses))/30
        self.rotation=Slerp(self.times,Rotation.from_quat(self.poses[:,[4,5,6,3]]))
    def at(self,t):
        local=float(np.clip(t-self.start,0,self.times[-1]))
        j=int(np.clip(np.searchsorted(self.times,local,side='right'),1,len(self.times)-1))
        a,b=self.poses[j-1:j+1];u=(local-self.times[j-1])*30
        q=a*(1-u)+b*u;q[3:7]=self.rotation(local).as_quat()[[3,0,1,2]]
        velocity=(b[7:]-a[7:])*30
        if t<self.start or t>self.start+self.times[-1]:velocity=np.zeros(29)
        return q,velocity


    def at_many(self,times):
        times=np.asarray(times,float);local=np.clip(times-self.start,0,self.times[-1])
        j=np.clip(np.searchsorted(self.times,local,side='right'),1,len(self.times)-1)
        a=self.poses[j-1];b=self.poses[j];u=(local-self.times[j-1])*30
        q=a*(1-u[:,None])+b*u[:,None]
        q[:,3:7]=self.rotation(local).as_quat()[:,[3,0,1,2]]
        v=(b[:,7:]-a[:,7:])*30
        v[(times<self.start)|(times>self.start+self.times[-1])]=0
        return q,v


@lru_cache(maxsize=2)
def _cuda_planner(path):
    from .ort_runtime import session
    # Share immutable weights; each Navigation retains its own context and plans.
    return session(path,'cuda',threads=1),threading.Lock()


class NeuralPlanner:
    def __init__(self,path=PLANNER,device=None,seed=None):
        self.seed=int(os.environ.get('G1_PLANNER_SEED','1234') if seed is None else seed)
        if not 0<=self.seed<2**31:raise ValueError('Planner seed must fit nonnegative int32')
        self.device=device or os.environ.get('G1_PLANNER_DEVICE','cpu')
        self.path=Path(path).resolve()
        self.run_lock=None
        if self.device=='remote':
            try:
                from .remote_planner import shared_remote
                self.session=shared_remote(str(self.path));self.last_ms=0.;return
            except Exception as error:
                print('Remote planner unavailable; using local CUDA: '+str(error),flush=True)
                self.device='cuda'
        if self.device=='cuda':
            self.session,self.run_lock=_cuda_planner(str(Path(path).resolve()))
            self.last_ms=0.
            return
        if self.device!='cpu':raise ValueError('Expected cpu or cuda planner')
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        opts.add_session_config_entry('session.inter_op.allow_spinning','0')
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        self.last_ms=0.
    def generate(self,context,speed,movement,heading,mode):
        feed=dict(context_mujoco_qpos=np.asarray(context,np.float32)[None],
            target_vel=np.array([max(speed,.01)],np.float32),mode=np.array([mode],np.int64),
            movement_direction=np.asarray(movement,np.float32)[None],
            facing_direction=np.array([[np.cos(heading),np.sin(heading),0]],np.float32),
            random_seed=np.array([getattr(self,'seed',1234)],np.int64),has_specific_target=np.zeros((1,1),np.int64),
            specific_target_positions=np.zeros((1,4,3),np.float32),specific_target_headings=np.zeros((1,4),np.float32),
            allowed_pred_num_tokens=np.array([[1]*6+[0]*5],np.int64),height=np.array([-1],np.float32))
        tick=time.perf_counter()
        lock=getattr(self,'run_lock',None)
        if lock is None:
            try:poses,count=self.session.run(None,feed)
            except Exception:
                if self.device!='remote':raise
                print('Remote planner lost; switching to local CUDA',flush=True)
                self.device='cuda';self.session,self.run_lock=_cuda_planner(str(self.path))
                with self.run_lock:poses,count=self.session.run(None,feed)
        else:
            with lock:poses,count=self.session.run(None,feed)
        self.last_ms=(time.perf_counter()-tick)*1000
        count=int(count.item())
        if not 4<=count<=64:raise ValueError('Invalid planner frame count')
        return poses[0,:count]


class PoseTransition:
    """Recenter a live pose at navigation exit, blending without resetting physics."""
    def __init__(self,source,current,t0,duration=1.):
        self.source=source;self.current=current.copy();self.t0=t0;self.duration=duration
        q,_=source.at(t0)
        actual_yaw=Rotation.from_quat(current[[4,5,6,3]]).as_euler('xyz')[2]
        source_yaw=Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
        self.rotation=Rotation.from_euler('z',actual_yaw-source_yaw)
        self.offset=current[:3]-self.rotation.apply(q[:3]);self.offset[2]=0
    def at_many(self,times):
        times=np.asarray(times,float)
        q,v=self.source.at_many(times);q=q.copy()
        q[:,:3]=self.rotation.apply(q[:,:3])+self.offset
        rotations=self.rotation*Rotation.from_quat(q[:,[4,5,6,3]])
        u=np.clip((times-self.t0)/self.duration,0,1);a=u*u*(3-2*u);da=6*u*(1-u)/self.duration
        v=a[:,None]*v+da[:,None]*(q[:,7:]-self.current[7:])
        q[:,:3]=(1-a[:,None])*self.current[:3]+a[:,None]*q[:,:3]
        q[:,7:]=(1-a[:,None])*self.current[7:]+a[:,None]*q[:,7:]
        current=Rotation.from_quat(self.current[[4,5,6,3]])
        blended=current*Rotation.from_rotvec((current.inv()*rotations).as_rotvec()*a[:,None])
        q[:,3:7]=blended.as_quat()[:,[3,0,1,2]]
        return q,v
    def at(self,t):
        q,v=self.source.at(t);q=q.copy()
        q[:3]=self.rotation.apply(q[:3])+self.offset
        q[3:7]=(self.rotation*Rotation.from_quat(q[[4,5,6,3]])).as_quat()[[3,0,1,2]]
        u=float(np.clip((t-self.t0)/self.duration,0,1));a=u*u*(3-2*u);da=6*u*(1-u)/self.duration
        v=a*v+da*(q[7:]-self.current[7:])
        q[:3]=(1-a)*self.current[:3]+a*q[:3]
        q[7:]=(1-a)*self.current[7:]+a*q[7:]
        q[3:7]=Slerp([0,1],Rotation.from_quat(np.array([self.current[[4,5,6,3]],q[[4,5,6,3]]])))(a).as_quat()[[3,0,1,2]]
        return q,v


def locomotion_mode(speed,run_requested=False):
    """Published SONIC planner ranges: slow .1-.8, walk .8-2.5, run 2.5+."""
    if speed<.04:return 0
    if run_requested and speed>=2.5:return 3
    return 1 if speed<.8 else 2


class Navigation:
    """Asynchronous 5 Hz planning, continuously sampled by the 50 Hz policy."""
    def __init__(self,planner=None,asynchronous=True,run_deceleration=1.2):
        self.run_deceleration=run_deceleration
        self.planner=planner or NeuralPlanner();self.asynchronous=asynchronous
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='sonic-planner') if asynchronous else None
        self.future=None;self.pending=None;self.active=None;self.request_start=0.
        self.max_run_speed=2.4;self.mode=0;self.command=np.zeros(3);self.velocity=np.zeros(3);self.heading=0.
        self.last_input=-np.inf;self.last_request=-np.inf;self.hold=None;self.calls=0;self.late=0
        self.error=None
    def enter(self,q,now):
        if self.future is not None:self.future.cancel();self.future=None
        self.active=self.pending=None;self.hold=np.asarray(q,float).copy();self.velocity[:]=0
        self.heading=Rotation.from_quat(self.hold[[4,5,6,3]]).as_euler('xyz')[2]
        self.last_request=-np.inf;self.last_input=now;self.command[:]=0
    def set_run_speed(self,speed):
        if not np.isfinite(speed) or not 1.<=speed<=2.8:return False
        self.max_run_speed=float(speed)
        if self.mode==2:
            magnitude=np.linalg.norm(self.command[:2])
            if magnitude>speed:self.command[:2]*=speed/magnitude
        return True

    def set_command(self,values,now):
        values=np.asarray(values,float)
        if values.shape!=(3,) or not np.isfinite(values).all():return False
        maximum=self.max_run_speed if self.mode==2 else .8
        self.command=np.clip(values,[-maximum,-.5,-1.],[maximum,.5,1.])
        speed=np.linalg.norm(self.command[:2])
        if speed>maximum:self.command[:2]*=maximum/speed
        self.last_input=now;return True
    def at(self,t):
        plan=self.pending if self.pending is not None and t>=self.pending.start else self.active
        if plan is None:return self.hold.copy(),np.zeros(29)
        return plan.at(t)
    def at_many(self,times):
        times=np.asarray(times,float);q=np.repeat(self.hold[None],len(times),axis=0);v=np.zeros((len(times),29))
        pending=times>=self.pending.start if self.pending is not None else np.zeros(len(times),bool)
        for plan,mask in [(self.active,~pending),(self.pending,pending)]:
            if plan is not None and np.any(mask):q[mask],v[mask]=plan.at_many(times[mask])
        return q,v

    def tick(self,q,sim_time,wall_time,dt):
        if self.hold is None:self.enter(q,wall_time)
        desired=self.command if wall_time-self.last_input<.3 and self.error is None else np.zeros(3)
        rates=np.array([.8,.6,1.5])
        if self.mode==2:rates[:2]=np.where(np.abs(desired[:2])<np.abs(self.velocity[:2]),[self.run_deceleration,.8],rates[:2])
        self.velocity+=np.clip(desired-self.velocity,-rates*dt,rates*dt)
        self.heading+=self.velocity[2]*dt
        if self.future is not None and self.future.done():
            try:
                self.pending=Plan(self.request_start,self.future.result());self.calls+=1;self.error=None
            except Exception as error:
                self.error=str(error);self.command[:]=0
            self.future=None
        if self.pending is not None and sim_time>=self.pending.start:
            self.active=self.pending;self.pending=None
        if self.active is not None and sim_time+.18>self.active.start+self.active.times[-1]:self.late+=1
        if self.future is None and sim_time-self.last_request>=.2-1e-8:
            start=sim_time+(.15 if self.asynchronous else 0.)
            context=np.array([self.at(start+i/30)[0] for i in range(4)])
            speed=float(np.linalg.norm(self.velocity[:2]))
            c,s=np.cos(self.heading),np.sin(self.heading)
            move=np.array([c*self.velocity[0]-s*self.velocity[1],s*self.velocity[0]+c*self.velocity[1],0])
            if speed>.001:move/=speed
            else:move[:]=0
            mode=locomotion_mode(speed,run_requested=self.mode==2)
            self.request_start=start;self.last_request=sim_time
            args=(context,speed,move,self.heading,mode)
            if self.asynchronous:self.future=self.pool.submit(self.planner.generate,*args)
            else:self.active=Plan(start,self.planner.generate(*args));self.calls+=1
    def close(self):
        if self.pool:self.pool.shutdown(wait=True,cancel_futures=True)


class NavigationUpperBody:
    """Planner legs plus a bounded upper-body reference, still tracked by SONIC.

    Does not write simulated joint positions or override motor actions. A stale
    live source holds the last target, so carrying does not drop the arm pose.
    """
    def __init__(self,navigation,current,max_speed=1.5):
        self.navigation=navigation
        self.upper=np.asarray(current,float)[19:36].copy()
        self.arms_only=False
        self.max_speed=max_speed
        self.blend_from=1.;self.blend_to=1.;self.blend_start=0.;self.blend_duration=.8
    def weight(self,t):
        u=float(np.clip((t-self.blend_start)/self.blend_duration,0,1))
        w=self.blend_from+(self.blend_to-self.blend_from)*u*u*(3-2*u)
        rate=(self.blend_to-self.blend_from)*6*u*(1-u)/self.blend_duration
        return w,rate
    def set_enabled(self,enabled,t,initial=False):
        self.blend_from=0. if initial else self.weight(t)[0]
        self.blend_to=float(bool(enabled));self.blend_start=t
    def update(self,target,dt):
        target=np.asarray(target,float)
        if target.shape!=(36,) or not np.isfinite(target).all():return False
        self.arms_only=False
        self.upper+=np.clip(target[19:36]-self.upper,-self.max_speed*dt,self.max_speed*dt)
        return True
    def update_arms(self,target,dt):
        target=np.asarray(target,float)
        if target.shape!=(14,) or not np.isfinite(target).all():return False
        self.arms_only=True
        self.upper[3:]+=np.clip(target-self.upper[3:],-self.max_speed*dt,self.max_speed*dt)
        return True
    def at(self,t):
        q,v=self.navigation.at(t);q=q.copy();v=v.copy()
        weight,rate=self.weight(t)
        start=3 if self.arms_only else 0
        difference=self.upper[start:]-q[19+start:36]
        v[12+start:29]=(1-weight)*v[12+start:29]+rate*difference
        q[19+start:36]+=weight*difference
        return q,v
