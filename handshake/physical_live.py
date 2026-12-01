"""General G1 ONNX tracker driven by buffered live retargeting, simulation only."""
import argparse,json,socket,struct,sys,time,threading
from collections import deque
from dataclasses import asdict
from pathlib import Path
import cv2,mujoco,numpy as np,onnxruntime as ort
from scipy.spatial.transform import Rotation,Slerp
from .frame_transport import FrameWriter
from .quest_controls import Controls,Orbit

HEADER=struct.Struct('<4sQ')
MAGIC=b'G1RF'


class ReferenceClock:
    """Causal jitter buffer: continuous physics, available future, no backwards time."""
    def __init__(self,minimum_delay,dt,horizon,reserve_ticks=0):
        self.minimum_delay=float(minimum_delay);self.dt=float(dt);self.horizon=float(horizon);self.time=None
        self.working_delay=self.minimum_delay
        self.reserve_ticks=reserve_ticks
    def reset(self):self.time=None;self.working_delay=self.minimum_delay
    def choose(self,deadline,oldest,newest):
        limit=newest-self.horizon-1e-6
        # Staying exactly on the newest available horizon makes reference time
        # alternate between stops and catch-up on a slow camera stream. Reserve
        # two control ticks after an underrun, then release that margin slowly.
        self.working_delay=max(self.minimum_delay,self.working_delay-.005*self.dt)
        if self.reserve_ticks and deadline-self.working_delay>limit:
            self.working_delay=deadline-limit+self.reserve_ticks*self.dt
        target=min(deadline-self.working_delay,limit)
        if target<oldest:return None
        if self.time is not None:
            # Recover excess delay gradually rather than jumping over motion.
            target=max(self.time,min(target,self.time+1.10*self.dt))
        if target>limit:return None
        self.time=target;return target
    def set_delay(self,value):
        if not np.isfinite(value) or not self.horizon+.02<=value<=1.:return False
        self.minimum_delay=float(value);return True


class ReferenceUnavailable(ValueError):
    """A live reference window is incomplete; physics must wait for input."""


def try_reference_step(tracker, source, timestamp):
    # Preflight the entire horizon before the tracker changes its history.
    try:
        times=timestamp+np.array([min(tracker.steps),max(tracker.steps)])*tracker.dt
        if hasattr(source,'at_many'):source.at_many(times)
        else:
            for at in times:source.at(at)
    except ReferenceUnavailable:
        return False
    tracker.step(source, timestamp)
    return True


class ReferenceBuffer:
    def __init__(self):self.samples=deque(maxlen=200);self._interpolation=None
    def add(self,stamp,q):
        q=np.asarray(q,dtype=float)
        if q.shape!=(36,) or not np.isfinite(q).all():return False
        norm=np.linalg.norm(q[3:7])
        if not .9<norm<1.1:return False
        if self.samples and stamp<=self.samples[-1][0]:return False
        q=q.copy();q[3:7]/=norm;self.samples.append((stamp,q));self._interpolation=None;return True
    def at_many(self,times):
        times=np.asarray(times,dtype=float)
        if self._interpolation is None and len(self.samples)>=2:
            ts=np.asarray([s[0] for s in self.samples]);qs=np.asarray([s[1] for s in self.samples])
            self._interpolation=ts,qs,Slerp(ts,Rotation.from_quat(qs[:,[4,5,6,3]]))
        ts=np.asarray([s[0] for s in self.samples]) if self._interpolation is None else self._interpolation[0]
        if len(ts)<2 or not np.isfinite(times).all() or np.any(times<ts[0]) or np.any(times>ts[-1]):
            raise ReferenceUnavailable('Requested reference outside buffered window')
        ts,qs,rotation=self._interpolation
        j=np.clip(np.searchsorted(ts,times,side='right'),1,len(ts)-1)
        span=ts[j]-ts[j-1];alpha=(times-ts[j-1])/span
        q=(1-alpha[:,None])*qs[j-1]+alpha[:,None]*qs[j]
        q[:,3:7]=rotation(times).as_quat()[:,[3,0,1,2]]
        velocity=(qs[j,7:]-qs[j-1,7:])/span[:,None]
        return q,velocity
    def at(self,t):
        q,v=self.at_many([t]);return q[0],v[0]


class GeneralTracker:
    def __init__(self,proto):
        sys.path.insert(0,str(proto))
        from deployment.contract import DeploymentContract
        from deployment import test_tracker_mujoco as runner
        from deployment.tracker_inputs import ActionFeedback,build_tracker_onnx_inputs
        self.runner=runner;self.build_inputs=build_tracker_onnx_inputs
        path=proto/'data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.onnx'
        self.contract=DeploymentContract.from_yaml(str(path.with_suffix('.yaml')))
        c=self.contract
        from .scene_style import floor_and_sky
        patch=runner._patch_mjcf_xml
        runner._patch_mjcf_xml=lambda path:floor_and_sky(patch(path))
        try:self.model,self.data=runner.load_mujoco_model(c.robot.mjcf_path,c.control.stiffness,c.control.damping,c.timing.physics_dt)
        finally:runner._patch_mjcf_xml=patch
        self.ref=mujoco.MjData(self.model);self.dt=c.timing.control_dt
        self.model.actuator_forcelimited[:]=1
        self.model.actuator_forcerange[:]=np.stack([-np.asarray(c.control.effort_limits),c.control.effort_limits],axis=1)
        assert tuple(self.model.joint(i).name for i in range(1,self.model.njnt))==tuple(c.robot.joint_names)
        opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        self.outputs=[o.name for o in self.session.get_outputs()]
        self.feedback={entry.key:ActionFeedback.from_input_entry(asdict(entry),29,pd_action_offset=c.control.pd_action_offset)
                       for entry in c.inputs if entry.kind=='last_actions'}
        self.steps=np.asarray(c.motion.future_step_indices)
        self.anchor=c.robot.anchor_body_index;self.body_ids=[self.model.body(n).id for n in c.robot.body_names]
        self.ready=False;self.frames=0;self.fallen=False;self.low_time=0.;self.timings=deque(maxlen=100)
        self.data.qpos[2]=.78;self.data.qpos[7:]=c.control.pd_action_offset
        mujoco.mj_forward(self.model,self.data)
    def reset(self,q):
        mujoco.mj_resetData(self.model,self.data);self.data.qpos[:]=q
        self.data.ctrl[:]=q[7:];mujoco.mj_forward(self.model,self.data)
        for f in self.feedback.values():f.reset()
        self.ready=True;self.fallen=False;self.low_time=0.;self.origin=q[:2].copy()
    def step(self,buffer,t):
        c=self.contract
        q,_=buffer.at(t)
        if not self.ready:self.reset(q)
        future={'dof_pos':[],'dof_vel':[],'body_pos':[],'body_rot':[]}
        for offset in self.steps*self.dt:
            target,velocity=buffer.at(t+offset)
            self.ref.qpos[:]=target;mujoco.mj_forward(self.model,self.ref)
            future['dof_pos'].append(target[7:]);future['dof_vel'].append(velocity)
            future['body_pos'].append(self.ref.xpos[self.body_ids].copy())
            future['body_rot'].append(self.ref.xquat[self.body_ids][:,[1,2,3,0]].copy())
        future={k:np.asarray(v,dtype=np.float32) for k,v in future.items()}
        state=self.runner.read_robot_state(self.data,self.anchor,c.robot.root_body_index)
        inputs=self.build_inputs(c,dof_pos=state['dof_pos'],dof_vel=state['dof_vel'],
            anchor_rot=state['body_rot'][self.anchor],root_local_ang_vel=state['root_local_ang_vel'],
            future_refs=future,action_histories={k:f.as_input() for k,f in self.feedback.items()})
        tick=time.perf_counter();outputs=dict(zip(self.outputs,self.session.run(self.outputs,inputs)))
        self.timings.append(1000*(time.perf_counter()-tick))
        target=outputs['joint_pos_targets'].reshape(29)
        if not np.isfinite(target).all():raise FloatingPointError('Policy returned nonfinite targets')
        if c.control.pd_target_max_accel is not None:raise ValueError('This host requires the shipped unclamped contract')
        for f in self.feedback.values():f.record(outputs[f.output_name])
        self.data.ctrl[:]=target
        for _ in range(c.timing.decimation):mujoco.mj_step(self.model,self.data)
        if not np.isfinite(self.data.qpos).all():raise FloatingPointError('Nonfinite physical state')
        torso=self.data.xpos[self.model.body('torso_link').id,2]
        low=self.data.qpos[2]<.35 and torso<.30
        self.low_time=self.low_time+self.dt if low else 0.
        self.fallen=self.low_time>=.5;self.frames+=1


def reset_scene_state(tracker,navigation,hard,now):
    """Soft: neutral robot at its current XY/yaw. Hard: initial whole scene."""
    xy=np.zeros(2) if hard else tracker.data.qpos[:2].copy()
    yaw=0. if hard else Rotation.from_quat(tracker.data.qpos[[4,5,6,3]]).as_euler('xyz')[2]
    home=np.r_[xy,.78,Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]],tracker.default]
    if hard:tracker.reset(home)
    else:tracker.reset_robot(home)
    if navigation is not None:navigation.enter(home,now);navigation.mode=1
    return home


def control_loop(tracker,args,sock,snapshot,lock,stop,navigation=None):
    """Own physics state; publish snapshots without blocking on image rendering."""
    quest_upper=None;quest_upper_at=-np.inf
    buffer=ReferenceBuffer();hands=deque(maxlen=200);horizon=max(tracker.steps)*tracker.dt;mode='live'
    clock=ReferenceClock(args.delay,tracker.dt,horizon)
    deadline=time.monotonic();last_report=deadline;last_frames=tracker.frames;hz=0.
    effective_delay=None;extended_ticks=0;control_ticks=0;ages=[];delays=[]
    status='WAITING FOR LIVE REFERENCE'
    nav_exit=False;pose_source=None;nav_blocked=None;nav_upper=None
    from .interaction_modes import HeadHeadingSteering
    head_steering=HeadHeadingSteering()
    paused=bool(getattr(args,'start_paused',False));resume_pose=False;carry_mode=bool(getattr(args,'navigation_upper_body',False))
    manual_command=np.zeros(3);manual_received=-np.inf;recenter_at=None
    if navigation is not None and carry_mode:
        from .sonic_navigation import NavigationUpperBody
        nav_upper=NavigationUpperBody(navigation,np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]])
    autopilot=None;last_autopilot_stamp=0;last_operator_received=-np.inf
    if getattr(args,'autopilot',False):
        from .autopilot import Autopilot
        autopilot=Autopilot(tracker.model,tracker.data)
    bar=None
    if getattr(args,"district",False):
        from .bar_interaction import BarPour
        bar=BarPour(tracker.model)
    try:
        while not stop.is_set():
            now=time.monotonic()
            try:
                while True:
                    raw=sock.recv(4096)
                    if raw[:4] in (b'G1AG',b'G1AS') and autopilot is not None:
                        from .autopilot_protocol import parse
                        parsed=parse(raw,now,last_autopilot_stamp)
                        if parsed is None:continue
                        last_autopilot_stamp,goal=parsed
                        if goal is None:
                            autopilot.cancel();navigation.set_command([0,0,0],now);manual_command[:]=0;manual_received=now
                        elif tracker.fallen or tracker.data.qpos[2]<.6:
                            autopilot.cancel('Сначала восстанови робота через RESET ROBOT')
                        elif navigation.mode not in (1,2):
                            autopilot.cancel('Для автопилота включи WALK или RUN')
                        elif carry_mode:
                            autopilot.cancel('Для автопилота нужен NORMAL без CARRY')
                        else:
                            autopilot.set_speed_mode(navigation.mode,navigation.max_run_speed)
                            autopilot.request(goal,tracker.data,now,last_autopilot_stamp)
                            manual_command[:]=0;manual_received=now;navigation.set_command([0,0,0],now)
                        autopilot.request_id=last_autopilot_stamp
                        continue
                    if raw in (b'G1RP',b'G1RW') and hasattr(tracker,'reset_robot'):
                        if autopilot is not None:autopilot.cancel('Сброс робота')
                        reset_scene_state(tracker,navigation,raw==b'G1RW',now)
                        if bar is not None and raw==b'G1RW':bar.reset()
                        paused=True;resume_pose=False;nav_exit=False;nav_blocked=None
                        carry_mode=False;nav_upper=None;pose_source=None
                        quest_upper=None;quest_upper_at=-np.inf
                        buffer=ReferenceBuffer();hands.clear();clock.reset();head_steering.reset()
                        manual_command[:]=0;manual_received=now
                        continue
                    if raw[:4]==b'G1PA' and len(raw)==8:
                        requested=struct.unpack_from('<I',raw,4)[0]
                        if requested in (0,1):last_operator_received=now
                        if requested in (0,1) and bool(requested)!=paused:
                            paused=bool(requested);head_steering.reset()
                            if not paused:
                                clock.reset();resume_pose=True;recenter_at=now+.4
                                manual_command[:]=0;manual_received=now
                                if navigation is not None:navigation.set_command([0,0,0],now)
                        continue
                    if raw[:4]==b'G1UP':
                        if len(raw)==164:
                            stamp=struct.unpack_from('<Q',raw,4)[0]/1e9
                            values=np.frombuffer(raw,dtype='<f4',offset=12).copy()
                            if np.isfinite(values).all() and 0<=now-stamp<.5 and stamp>quest_upper_at:
                                quest_upper=values;quest_upper_at=stamp
                        continue
                    if raw[:4]==b'G1CY' and len(raw)==8:
                        requested=struct.unpack_from('<I',raw,4)[0]
                        if requested in (0,1) and bool(requested)!=carry_mode:
                            carry_mode=bool(requested);head_steering.reset()
                            if autopilot is not None and autopilot.active:
                                autopilot.cancel('Переключение режима рук');navigation.set_command([0,0,0],now)
                            if navigation is not None and navigation.mode:
                                if nav_upper is None and carry_mode:
                                    from .sonic_navigation import NavigationUpperBody
                                    nav_upper=NavigationUpperBody(navigation,np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]])
                                    nav_upper.set_enabled(True,tracker.data.time,initial=True)
                                elif nav_upper is not None:nav_upper.set_enabled(carry_mode,tracker.data.time)
                            elif navigation is not None:nav_upper=None
                        continue
                    if raw[:4]==b'G1SP' and len(raw)==8 and navigation is not None:
                        value=struct.unpack_from('<f',raw,4)[0]
                        if navigation.set_run_speed(value) and autopilot is not None:
                            autopilot.set_speed_mode(2 if navigation.mode==2 else 1,navigation.max_run_speed)
                        continue
                    if raw[:4]==b'G1HD' and len(raw)==16:
                        yaw,pitch,enabled=struct.unpack_from('<fff',raw,4)
                        head_steering.update(yaw,enabled==1.,now,pitch)
                        if np.isfinite([yaw,pitch,enabled]).all():last_operator_received=now
                        continue
                    if raw==b'G1HC':recenter_at=now+.8;continue
                    if paused and raw[:4] in (b'G1NV',b'G1RS'):continue
                    if raw[:4]==b'G1NV' and len(raw)==16 and navigation is not None:
                        values=struct.unpack_from('<fff',raw,4)
                        if autopilot is not None and autopilot.active:
                            if not np.isfinite(values).all():continue
                            if np.max(np.abs(values))>.08:autopilot.cancel('Ручное управление стиком')
                            else:continue
                        if navigation.set_command(values,now):
                            manual_command[:]=navigation.command;manual_received=now
                        continue
                    if raw[:4]==b'G1NM' and len(raw)==8 and navigation is not None:
                        requested=struct.unpack_from('<I',raw,4)[0]
                        if autopilot is not None and autopilot.active and requested not in (1,2):
                            autopilot.cancel('Смена режима движения');navigation.set_command([0,0,0],now)
                        if requested in (1,2):
                            if navigation.mode==0:
                                tilt=Rotation.from_quat(tracker.data.qpos[[4,5,6,3]]).as_euler('xyz')[:2]
                                if tracker.fallen or tracker.data.qpos[2]<.6 or np.max(abs(tilt))>.4:
                                    nav_blocked='STAND UP BEFORE WALK';continue
                                q=np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]]
                                navigation.enter(q,now);tracker.ready=True;nav_upper=None
                                if carry_mode:
                                    from .sonic_navigation import NavigationUpperBody
                                    nav_upper=NavigationUpperBody(navigation,q)
                            navigation.mode=requested;nav_exit=False;nav_blocked=None
                            if autopilot is not None:autopilot.set_speed_mode(requested,navigation.max_run_speed)
                        elif requested==0:
                            nav_blocked=None
                            if paused:navigation.mode=0;nav_exit=False
                            elif navigation.mode:nav_exit=True
                        continue
                    if raw==b'G1RS':
                        if autopilot is not None:autopilot.cancel('Сброс робота')
                        if navigation is not None and navigation.mode:
                            yaw=Rotation.from_quat(tracker.data.qpos[[4,5,6,3]]).as_euler('xyz')[2]
                            home=np.r_[tracker.data.qpos[:2],.78,Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]],tracker.default]
                            tracker.reset(home);navigation.enter(home,now)
                        else:tracker.ready=False;tracker.fallen=False
                        clock.reset();pose_source=None;continue
                    if len(raw)==8 and raw[:4]==b'G1DL':
                        clock.set_delay(struct.unpack_from('<f',raw,4)[0]);continue
                    if len(raw) not in (HEADER.size+36*4,HEADER.size+60*4):continue
                    magic,stamp=HEADER.unpack_from(raw);age=now-stamp/1e9
                    if magic in (MAGIC,b'G1RT',b'G1RH') and -.05<age<.5:
                        values=np.frombuffer(raw,dtype='<f4',offset=HEADER.size)
                        if not np.isfinite(values).all():continue
                        incoming_mode='recorded_test' if magic==b'G1RT' else 'live'
                        if incoming_mode!=mode:buffer=ReferenceBuffer();hands.clear();tracker.ready=False;mode=incoming_mode;clock.reset();pose_source=None
                        if buffer.add(stamp/1e9,values[:36]) and magic==b'G1RH' and len(values)==60:
                            hands.append((stamp/1e9,values[36:].copy()))
            except BlockingIOError:pass
            if now>=deadline:
                previous_frames=tracker.frames
                tick_deadline=deadline;deadline=max(deadline+tracker.dt,now-.05)
                robot_yaw=Rotation.from_quat(tracker.data.qpos[[4,5,6,3]]).as_euler('xyz')[2]
                if recenter_at is not None and now>=recenter_at:
                    head_steering.recenter(robot_yaw);recenter_at=None
                head_view=head_steering.view(robot_yaw,now,carry_mode,manual_command[2] if now-manual_received<.3 else 0.,follow_body=bool(navigation is not None and navigation.mode))
                tracker.viewer_heading=head_view[0] if head_view is not None and now-head_steering.received<.4 else None
                tracker.viewer_pitch=head_view[1] if tracker.viewer_heading is not None else None
                if autopilot is not None and paused:autopilot.command(tracker.data,robot_yaw,navigation.heading,now,paused=True)
                if paused:
                    status='PAUSED BY USER'
                elif navigation is not None and navigation.mode:
                    if tracker.fallen:
                        status='FALL: PRESS RESET'
                        if autopilot is not None and autopilot.active:autopilot.cancel('Робот упал')
                    else:
                        if nav_exit:navigation.set_command([0,0,0],now)
                        current=np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]]
                        auto_running=autopilot is not None and autopilot.active
                        if auto_running:
                            if nav_upper is not None:
                                autopilot.poll(now);autopilot.message='Жду возврата рук в обычную походку';auto_command=np.zeros(3)
                            else:auto_command=autopilot.command(tracker.data,robot_yaw,navigation.heading,now,operator_present=now-last_operator_received<1.)
                            navigation.set_command(auto_command,now)
                        elif not nav_exit and now-manual_received<.3:
                            yaw=Rotation.from_quat(tracker.data.qpos[[4,5,6,3]]).as_euler('xyz')[2]
                            navigation.set_command(head_steering.command(manual_command,yaw,now,carry_mode),manual_received)
                        navigation.tick(current,tracker.data.time,now,tracker.dt)
                        if hands and getattr(tracker,'inspire',False):tracker.set_fingers(hands[-1][1])
                        tracker.ready=True
                        if nav_upper is not None and carry_mode and quest_upper is not None and now-quest_upper_at<.5:
                            nav_upper.update_arms(quest_upper[:14],tracker.dt)
                            if getattr(tracker,"inspire",False):tracker.set_fingers(quest_upper[14:])
                        if nav_upper is not None and carry_mode and buffer.samples and now-buffer.samples[-1][0]<.5:
                            selected=now-clock.minimum_delay
                            if buffer.samples[0][0]<=selected<=buffer.samples[-1][0]:
                                upper_target,_=buffer.at(selected);nav_upper.update(upper_target,tracker.dt)
                        if nav_upper is not None and not carry_mode and nav_upper.weight(tracker.data.time)[0]<1e-8:
                            nav_upper=None
                        tracker.step(nav_upper or navigation,tracker.data.time)
                        effective_delay=None
                        status='STOPPING FOR POSE' if nav_exit else 'RUN' if navigation.mode==2 else 'WALK'
                        if nav_exit and np.linalg.norm(navigation.velocity)<.025 and np.linalg.norm(tracker.data.qvel[:2])<.25:
                            status='STOPPED: WAITING FOR POSE'
                            if buffer.samples and now-buffer.samples[-1][0]<.5:
                                clock.reset();selected=clock.choose(tick_deadline,buffer.samples[0][0],buffer.samples[-1][0])
                                if selected is not None:
                                    from .sonic_navigation import PoseTransition
                                    current=np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]]
                                    pose_source=PoseTransition(buffer,current,selected)
                                    head_steering.recenter(robot_yaw)
                                    navigation.mode=0;nav_exit=False
                elif not buffer.samples or now-buffer.samples[-1][0]>.5:
                    status='PAUSED: TRACKING LOST';clock.reset();effective_delay=None
                    if tracker.ready:resume_pose=True
                elif tracker.fallen:status='FALL: PRESS RESET'
                else:
                    target_time=clock.choose(tick_deadline,buffer.samples[0][0],buffer.samples[-1][0])
                    if target_time is None:status='BUFFERING REFERENCE'
                    else:
                        effective_delay=now-target_time;control_ticks+=1
                        extended_ticks+=int(effective_delay>clock.minimum_delay+.005)
                        ages.append(now-buffer.samples[-1][0]);delays.append(effective_delay)
                        if hands and getattr(tracker,'inspire',False):
                            ht=np.array([x[0] for x in hands]);hq=np.array([x[1] for x in hands])
                            tracker.set_fingers(np.array([np.interp(target_time,ht,hq[:,j]) for j in range(24)]))
                        if resume_pose:
                            from .sonic_navigation import PoseTransition
                            pose_source=PoseTransition(buffer,np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]],target_time)
                            resume_pose=False
                        if try_reference_step(tracker,pose_source or buffer,target_time):
                            status='RECORDED TEST' if mode=='recorded_test' else 'PHYSICS LIVE'
                        else:
                            # Input can restart or lose its future horizon during
                            # a navigation-to-pose transition. Keep physics intact.
                            clock.reset();resume_pose=True;pose_source=None
                            status='BUFFERING REFERENCE'
                if getattr(tracker,'players',None) and not paused and tracker.frames==previous_frames:
                    tracker.step_hold()
                if nav_blocked and navigation.mode==0:status=nav_blocked
                if bar is not None:bar.update(tracker.data)
                with lock:snapshot.update(activity=tracker.crowd.activity_status() if getattr(tracker,'crowd',None) else None,players=tracker.players.status() if getattr(tracker,'players',None) else None,v=tracker.data.qvel.copy(),speed_m_s=float(np.linalg.norm(tracker.data.qvel[:2])),bar=bar.state() if bar else None,mocap_pos=tracker.data.mocap_pos.copy(),mocap_quat=tracker.data.mocap_quat.copy(),q=tracker.data.qpos.copy(),state=status,frames=tracker.frames,fallen=tracker.fallen,hz=hz,
                                          delay=effective_delay,minimum_delay=clock.minimum_delay,paused=paused,carry_mode=carry_mode,upper_source=('D415 + QUEST' if buffer.samples and now-buffer.samples[-1][0]<.5 else 'QUEST' if now-quest_upper_at<.5 else 'WAITING FOR QUEST'),head_view=head_view)
            if now-last_report>=1:
                hz=(tracker.frames-last_frames)/(now-last_report)
                state=dict(timestamp=now,backend=args.backend,state=status,frames=tracker.frames,fallen=tracker.fallen,
                    players=tracker.players.status() if getattr(tracker,'players',None) else None,
                    crowd=tracker.crowd.status() if getattr(tracker,'crowd',None) else None,
                    autopilot=autopilot.status() if autopilot else dict(enabled=False),operator_age_s=float(now-last_operator_received) if np.isfinite(last_operator_received) else None,
                    mode=mode,paused=paused,carry_mode=carry_mode,fullbody_reference_age_s=float(now-buffer.samples[-1][0]) if buffer.samples else None,quest_upper_age_s=float(now-quest_upper_at) if quest_upper_at>0 else None,wall_time_monotonic=now,head_view=head_view,policy_device=getattr(tracker,'device','cpu'),navigation_mode=navigation.mode if navigation else 0,
                    planner_ms=navigation.planner.last_ms if navigation else None,planner_device=navigation.planner.device if navigation else None,
                    planner_calls=navigation.calls if navigation else 0,
                    buffer_delay_s=clock.minimum_delay,effective_delay_s=effective_delay,
                    input_age_s=now-buffer.samples[-1][0] if buffer.samples else None,
                    input_age_p95_s=float(np.percentile(ages,95)) if ages else None,
                    effective_delay_p95_s=float(np.percentile(delays,95)) if delays else None,
                    extended_delay_ticks=extended_ticks,control_ticks=control_ticks,
                    physics_hz=hz,realtime_factor=hz*tracker.dt,step_stages_median_ms=np.median(tracker.stage_timings,axis=0).tolist() if getattr(tracker,'stage_timings',None) else None,inference_median_ms=float(np.median(tracker.timings)) if tracker.timings else None,
                    speed_m_s=float(np.linalg.norm(tracker.data.qvel[:2])),run_speed_limit_m_s=navigation.max_run_speed if navigation else None,pose_xy=tracker.data.qpos[:2].tolist(),heading_rad=float(robot_yaw),world='district' if getattr(args,'district',False) else 'small',
                    root_xy_drift_m=float(np.linalg.norm(tracker.data.qpos[:2]-tracker.origin)) if tracker.ready else None)
                Path(getattr(args,'status_file','/tmp/g1_physics_live.json')).write_text(json.dumps(state)+'\n');print(json.dumps(state),flush=True)
                last_report=now;last_frames=tracker.frames
                ages=[];delays=[]
            stop.wait(.0005)
    except BaseException as error:
        with lock:snapshot['error']=repr(error)
        stop.set();raise
    finally:
        if autopilot is not None:autopilot.close()
        if getattr(tracker,"crowd",None) is not None:tracker.crowd.close()


def main():
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proto',type=Path,default=Path('/home/al/Github/ProtoMotions'))
    p.add_argument('--port',type=int,default=15562);p.add_argument('--delay',type=float,default=.25)
    p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--spawn',type=float,nargs=3,metavar=('X','Y','YAW'),help='start standing at this ground-plane pose; radians')
    p.add_argument('--backend',choices=['protomotions','twist2','sonic'],default='sonic')
    p.add_argument('--scene',type=Path,help='MolmoSpaces house MJCF; optional isolated world')
    p.add_argument('--second-house',action='store_true')
    p.add_argument('--autopilot',action='store_true',help='A* goals and regulated pure pursuit; flat ground, WALK/RUN NORMAL')
    p.add_argument('--crowd',action='store_true',help='Physical SONIC residents and labelled motion performers; requires district')
    p.add_argument('--district',action='store_true',help='Expanded sourced district; requires district_assets cache')
    p.add_argument('--physics-dt',type=float,default=.001)
    p.add_argument('--start-paused',action='store_true')
    p.add_argument('--navigation-upper-body',action='store_true',help='experimental planner legs plus live upper-body SONIC reference')
    p.add_argument('--render-fps',type=float,default=30)
    p.add_argument('--fpv-fps',type=float,default=20)
    p.add_argument('--fpv-width',type=int,default=1280)
    p.add_argument('--fpv-height',type=int,default=720)
    p.add_argument('--fpv',action='store_true',help='publish 110 degree horizontal FPV at 960x540')
    p.add_argument('--control-port',type=int,default=15563)
    p.add_argument('--frame-name',default='g1_physics_xr_rgb')
    p.add_argument('--fpv-name',default='g1_world_fpv')
    p.add_argument('--navigation',action='store_true',help='enable SONIC neural planner and Quest stick commands')
    p.add_argument('--status-file',default='/tmp/g1_physics_live.json')
    p.add_argument('--policy-device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--desktop-players',type=int,default=int(__import__('os').environ.get('G1_DESKTOP_PLAYERS','0')))
    p.add_argument('--lan-port',type=int,default=8771)
    p.add_argument('--desktop-only',action='store_true',help='render browser views only; no Quest video feeds')
    args=p.parse_args()
    if not 0<=args.desktop_players<=4:raise ValueError('desktop-players must be 0..4')
    if args.desktop_players and (args.backend!='sonic' or not args.scene or not args.navigation):
        raise ValueError('Desktop players require SONIC navigation and a scene')
    if args.autopilot and (args.backend!='sonic' or not args.scene or not args.navigation):
        raise ValueError('Autopilot requires SONIC navigation and a scene')
    if args.crowd and (not args.district or args.backend!='sonic'):raise ValueError('Crowd requires SONIC district')
    if args.backend=='twist2':
        from .twist_tracker import TwistTracker
        tracker=TwistTracker()
    elif args.backend=='sonic':
        from .sonic_tracker import SonicTracker
        tracker=SonicTracker(inspire=True,device=args.policy_device,scene=args.scene,second_house=args.second_house,physics_dt=args.physics_dt,district=args.district,crowd=args.crowd,desktop_players=args.desktop_players)
    else:tracker=GeneralTracker(args.proto)
    if args.spawn is not None:
        if args.backend!='sonic' or not np.isfinite(args.spawn).all():raise ValueError('Spawn needs SONIC and finite X/Y/yaw')
        x,y,yaw=args.spawn
        home=np.r_[x,y,.78,Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]],tracker.default]
        tracker.reset_robot(home)
    if args.crowd:
        from .crowd import Crowd
        tracker.crowd=Crowd(tracker)
    lan=None;player_renderer=None;skills_server=None
    if args.crowd and tracker.crowd.moves is not None:
        from .skills_server import SkillsServer
        skills_server=SkillsServer(tracker.crowd.moves,omni=tracker.crowd.omni)
    if args.desktop_players:
        from .desktop_lan import Lobby,LanServer
        from .desktop_players import Players,PlayerRenderer
        lobby=Lobby(args.desktop_players)
        tracker.players=Players(tracker,lobby)
        lan=LanServer(lobby,port=args.lan_port)
    horizon=float(max(tracker.steps)*tracker.dt)
    if args.delay<horizon+.02:raise ValueError('Buffer delay must cover future horizon plus transport margin')
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('127.0.0.1',args.port));sock.setblocking(False)
    controls=Controls(args.control_port);orbit=Orbit();orbit.yaw[1]=0;orbit.distance[1]=2.7
    tracker.model.vis.global_.offwidth=args.fpv_width if args.fpv else 400;tracker.model.vis.global_.offheight=max(720,args.fpv_height)
    tracker.model.vis.quality.offsamples=0;tracker.model.vis.headlight.ambient[:]=.2 if args.scene else .4
    if args.scene:tracker.model.vis.headlight.diffuse[:]=.2
    if args.scene:tracker.model.geom('floor').group=0
    else:tracker.model.geom_group[tracker.model.geom_bodyid==0]=2
    visual_options=mujoco.MjvOption();visual_options.geomgroup[0]=0
    visual_options.geomgroup[3:5]=0
    fpv_options=mujoco.MjvOption();fpv_options.geomgroup[:]=visual_options.geomgroup
    if args.fpv:
        for index in range(tracker.model.ngeom):
            mesh=int(tracker.model.geom_dataid[index])
            if tracker.model.geom_type[index]==mujoco.mjtGeom.mjGEOM_MESH and mesh>=0 and tracker.model.mesh(mesh).name=='head_link' and tracker.model.body_rootid[tracker.model.geom_bodyid[index]]==tracker.model.body('pelvis').id:
                if tracker.model.geom_group[index]==1:tracker.model.geom_group[index]=5
        visual_options.geomgroup[5]=1;fpv_options.geomgroup[5]=0
    renderer=mujoco.Renderer(tracker.model,height=720,width=400)
    if args.desktop_players:
        player_renderer=PlayerRenderer(tracker.players)
    writer=FrameWriter(720,400,name=args.frame_name)
    fpv_renderer=mujoco.Renderer(tracker.model,height=args.fpv_height,width=args.fpv_width) if args.fpv else None
    fpv_writer=FrameWriter(args.fpv_height,args.fpv_width,name=args.fpv_name) if args.fpv else None
    last_fpv=0.
    cam=mujoco.MjvCamera();start=time.monotonic();last_render=0
    visual=mujoco.MjData(tracker.model)
    snapshot=dict(q=tracker.data.qpos.copy(),state='WAITING FOR LIVE REFERENCE',frames=0,fallen=False,hz=0.,
                  delay=None,minimum_delay=args.delay)
    lock=threading.Lock();stop=threading.Event()
    navigation=None
    if args.navigation:
        if args.backend!='sonic':raise ValueError('Navigation requires SONIC')
        from .sonic_navigation import Navigation
        navigation=Navigation()
        if args.scene:
            navigation.enter(np.r_[tracker.data.qpos[:7],tracker.data.qpos[tracker.body_q]],time.monotonic())
            navigation.mode=1;tracker.ready=True
    sys.setswitchinterval(.001)
    worker=threading.Thread(target=control_loop,args=(tracker,args,sock,snapshot,lock,stop,navigation),daemon=True);worker.start()
    print(f'{args.backend} physics ready; UDP15562, target {1/tracker.dt:.0f}Hz, {args.policy_device} ONNX, buffer {args.delay*1000:.0f}ms',flush=True)
    if skills_server:
        skills_server.start();print('G1 Moves: http://127.0.0.1:8792/ (60 policies; explicit NPC reset)',flush=True)
    if lan:
        lan.start()
        addresses={'127.0.0.1'}
        probe=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:
            probe.connect(('192.0.2.1',9));addresses.add(probe.getsockname()[0])
        except OSError:pass
        finally:probe.close()
        for address in sorted(addresses):print(f'LAN ({args.desktop_players} players): http://{address}:{args.lan_port}/#{lobby.token}',flush=True)
    try:
        while not stop.is_set() and (not args.seconds or time.monotonic()-start<args.seconds):
            now=time.monotonic()
            for command in controls.read():
                if command[0]==4:
                    value=command[1]
                    if value in (0.,1.,2.):sock.sendto(struct.pack('<4sI',b'G1NM',int(value)),('127.0.0.1',args.port))
                    continue
                if command[0] in (6,7):
                    if command[1] in (0.,1.):
                        magic=b'G1PA' if command[0]==6 else b'G1CY'
                        sock.sendto(struct.pack('<4sI',magic,int(command[1])),('127.0.0.1',args.port))
                    continue
                if command[0]==8:
                    sock.sendto(struct.pack('<4sfff',b'G1HD',*command[1:]),('127.0.0.1',args.port));continue
                if command[0] in (11,12):
                    from .autopilot_protocol import goal_packet,stop_packet
                    packet=goal_packet(command[1],command[2]) if command[0]==11 else stop_packet()
                    sock.sendto(packet,('127.0.0.1',args.port));continue
                if command[0]==10:
                    if command[1] in (0.,1.):
                        sock.sendto(b'G1RW' if command[1]==1 else b'G1RP',('127.0.0.1',args.port))
                    continue
                if command[0]==13:
                    sock.sendto(struct.pack('<4sf',b'G1SP',command[1]),('127.0.0.1',args.port));continue
                if command[0]==9:
                    sock.sendto(b'G1HC',('127.0.0.1',args.port));continue
                if command[0]==5:
                    sock.sendto(struct.pack('<4sfff',b'G1NV',*command[1:]),('127.0.0.1',args.port));continue
                if command[0]==3:
                    sock.sendto(b'G1RS',('127.0.0.1',args.port));continue
                orbit.apply(*command)
            render_due=not args.desktop_only and now-last_render>=1/args.render_fps
            fpv_due=not args.desktop_only and fpv_renderer is not None and now-last_fpv>=1/args.fpv_fps
            player_due=player_renderer is not None and now-player_renderer.last>=1/15 and bool(lobby.views())
            if render_due or fpv_due or player_due:
                with lock:state=snapshot.copy()
                visual.qpos[:]=state['q']
                if 'v' in state:visual.qvel[:]=state['v']
                if 'mocap_pos' in state:
                    visual.mocap_pos[:]=state['mocap_pos'];visual.mocap_quat[:]=state['mocap_quat']
                mujoco.mj_kinematics(tracker.model,visual);mujoco.mj_comPos(tracker.model,visual);mujoco.mj_camlight(tracker.model,visual)
                if render_due:
                    status=state['state']
                    from .world_scene import follow_torso_camera
                    follow_torso_camera(cam,tracker.model,visual)
                    heading=Rotation.from_quat(visual.qpos[[4,5,6,3]]).as_euler('xyz',degrees=True)[2]
                    cam.azimuth=heading+orbit.yaw[1];cam.elevation=orbit.pitch[1];cam.distance=orbit.distance[1]
                    renderer.update_scene(visual,camera=cam,scene_option=visual_options)
                    if args.scene:
                        from .world_scene import keep_camera_inside_room
                        if keep_camera_inside_room(tracker.model,visual,cam,renderer.scene):
                            renderer.update_scene(visual,camera=cam,scene_option=visual_options)
                    if args.district:
                        from .bar_interaction import draw_bar
                        draw_bar(renderer.scene,tracker.model,visual,state.get('bar'))
                    from .zone_activity import publish_camera
                    publish_camera(tracker,'third',renderer.scene)
                    frame=renderer.render()
                    cv2.rectangle(frame,(5,8),(395,120 if state.get('activity') else 98),(22,22,22),-1)
                    color=(255,100,90) if state['fallen'] else (80,225,170) if status in ('PHYSICS LIVE','WALK','RUN') else (245,195,80)
                    delay_text=f'{state["delay"]*1000:.0f}ms' if state['delay'] is not None else '--'
                    control_text=('CARRY: '+state.get('upper_source','WAITING FOR QUEST') if state.get('carry_mode') else 'NORMAL GAIT') if status in ('WALK','RUN','STOPPING FOR POSE','STOPPED: WAITING FOR POSE') else f'{args.backend} | delay {delay_text} (min {state["minimum_delay"]*1000:.0f})'
                    for label,y in [(status,34),(control_text,60),
                                    (f'{state["hz"]:.0f}Hz | {state.get("speed_m_s",0):.2f}m/s | step {state["frames"]}',85)]:
                        cv2.putText(frame,label,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
                    if state.get('activity'):
                        areas=state['activity']
                        area_text='Areas active: pause fallback' if areas.get('error') else f"Areas: {areas['active']} active / {areas['paused']} paused"
                        if areas.get('simulation_distance_m'):area_text+=f" | {areas['simulation_distance_m']:.0f}m"
                        cv2.putText(frame,area_text,(12,109),cv2.FONT_HERSHEY_SIMPLEX,.45,(180,220,220),1,cv2.LINE_AA)
                    writer.write(frame);last_render=now
                if fpv_due:
                    from .world_scene import fpv_camera
                    from .bar_interaction import draw_bar
                    fpv_renderer.update_scene(visual,camera=cam,scene_option=fpv_options)
                    fpv_camera(fpv_renderer.scene,tracker.model,visual,width=args.fpv_width,height=args.fpv_height,look=state.get('head_view'))
                    if args.district:
                        fpv_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
                        draw_bar(fpv_renderer.scene,tracker.model,visual,state.get('bar'))
                    from .zone_activity import publish_camera
                    publish_camera(tracker,'fpv',fpv_renderer.scene)
                    fpv_writer.write(fpv_renderer.render());last_fpv=now
                if player_renderer:player_renderer.render(visual,state)
            time.sleep(.001)
    except KeyboardInterrupt:pass
    finally:
        stop.set();worker.join(timeout=5);sock.close();controls.close();renderer.close();writer.close()
        if fpv_renderer:fpv_renderer.close();fpv_writer.close()
        if navigation:navigation.close()
        if lan:lan.close()
        if player_renderer:player_renderer.close()
        if getattr(tracker,'players',None):tracker.players.close()
        if skills_server:skills_server.close()
    if 'error' in snapshot:raise RuntimeError(snapshot['error'])


if __name__=='__main__':main()
