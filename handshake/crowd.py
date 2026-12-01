"""Three SONIC neighbours, two physical PPO boxers and visual venue performers.

Physical neighbours share the hero's MuJoCo world and ONNX sessions. Each has
its own proprioception, action history and neural locomotion planner state.
Venue performers are motion playback, not learned interactive opponents.
"""
from collections import deque
from pathlib import Path
import copy
import time
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .crowd_layout import RESIDENTS,ROUTES,selected_residents
from .crowd_scene import robot_root
from .sonic_navigation import Navigation,NeuralPlanner

CACHE=Path.home()/'.cache/g1-world/crowd'
DANCE=Path(__file__).resolve().parents[1]/'dance_sim/assets/policies/mimic/dance1_subject2_16s_faststart/params/dance1_subject2_16s_faststart.npz'

class Motion:
    def __init__(self,path):
        with np.load(path) as source:
            self.joints=np.asarray(source['joint_pos'],float)
            self.pos=np.asarray(source['body_pos_w'][:,0],float)
            self.quat=np.asarray(source['body_quat_w'][:,0],float)
            self.fps=float(source['fps'].item())
        if self.joints.shape[1]!=29 or not all(np.isfinite(v).all() for v in (self.joints,self.pos,self.quat)):
            raise ValueError('Invalid NPC motion '+str(path))
        self.duration=(len(self.joints)-1)/self.fps;self.blend=.9
        self.rot=Slerp(np.arange(len(self.quat))/self.fps,Rotation.from_quat(self.quat[:,[1,2,3,0]]))
        self.origin=self.pos[0].copy();self.origin[2]=0
        self.heading=Rotation.from_quat(self.quat[0,[1,2,3,0]]).as_euler('xyz')[2]
    def at(self,t):
        t=t%(self.duration+self.blend)
        if t<=self.duration:
            k=min(int(t*self.fps),len(self.joints)-2);a=t*self.fps-k
            q=(1-a)*self.joints[k]+a*self.joints[k+1]
            p=(1-a)*self.pos[k]+a*self.pos[k+1]
            r=self.rot(t)
        else:
            a=(t-self.duration)/self.blend;a=a*a*(3-2*a)
            q=(1-a)*self.joints[-1]+a*self.joints[0];p=(1-a)*self.pos[-1]+a*self.pos[0]
            r=Slerp([0,1],Rotation.from_quat(self.quat[[-1,0]][:,[1,2,3,0]]))(a)
        local=Rotation.from_euler('z',-self.heading)
        return np.r_[local.apply(p-self.origin),(local*r).as_quat()[[3,0,1,2]],q]

class Crowd:
    def __init__(self,hero,asynchronous=True):
        self.tick=0;self.hero=hero;self.model=hero.model;self.data=hero.data;self.walkers=[];self.performers=[];self.timings=deque(maxlen=100)
        residents=selected_residents()
        self.planner=NeuralPlanner()
        from .crowd_boxing import Boxing
        self.boxing=Boxing(self.model,self.data,[r for r in residents if r.role=='spar'])
        self.names=[hero.model.joint(int(hero.model.dof_jntid[v])).name for v in hero.body_v]
        # One tiny FK model is reused for all visual performers.
        self.fk=mujoco.MjModel.from_xml_string(ET.tostring(robot_root(),encoding='unicode'));self.fkd=mujoco.MjData(self.fk)
        self.fk_q=np.array([self.fk.joint(n).qposadr[0] for n in self.names])
        clips={}
        for r in residents:
            prefix='npc_'+r.name+'_'
            if r.role in ('walk','run'):
                c=copy.copy(hero);c.crowd=None;c.inspire=False
                root=self.model.joint(prefix+'floating_base_joint')
                c.root_q=int(root.qposadr[0]);c.root_v=int(root.dofadr[0])
                c.body_q=np.array([self.model.joint(prefix+n).qposadr[0] for n in self.names])
                c.body_v=np.array([self.model.joint(prefix+n).dofadr[0] for n in self.names])
                c.body_a=np.array([self.model.actuator(prefix+hero.model.actuator(int(a)).name).id for a in hero.body_a])
                c.timings=deque(maxlen=100);c.history=deque(maxlen=10);c.last_action=np.zeros(29)
                self.model.dof_armature[c.body_v]=self.model.dof_armature[hero.body_v]
                nav=Navigation(self.planner,asynchronous=asynchronous,run_deceleration=.8)
                self.walkers.append(dict(resident=r,controller=c,nav=nav,waypoint=1,target=c.default.copy(),fallen=False))
            elif r.role!='spar':
                motion=None
                if r.role!='idle':
                    key=r.role
                    if key not in clips:clips[key]=Motion(DANCE if key=='dance' else CACHE/'boxing.npz')
                    motion=clips[key]
                ids=[];bids=[]
                for body in range(1,self.fk.nbody):
                    name=self.fk.body(body).name
                    ids.append(self.model.body_mocapid[self.model.body(prefix+name).id]);bids.append(body)
                self.performers.append((r,motion,np.array(ids),np.array(bids)))
        from .visual_kinematics import VisualKinematics
        self.visual_cache={}
        for r,motion,ids,bids in self.performers:
            key=id(motion)
            if key not in self.visual_cache:
                pose=motion.at if motion else lambda t:np.r_[0,0,.78,1,0,0,0,self.hero.default]
                self.visual_cache[key]=VisualKinematics(self.fk,self.fk_q,pose,motion.duration+motion.blend if motion else None)
        from .extra_npcs import enabled,ExtraCrowd
        self.extra=ExtraCrowd(self.model,self.data) if enabled() else None
        if self.extra:self.extra.hero=hero
        from .microduck_npc import enabled,MicroduckCrowd
        self.microduck=MicroduckCrowd(self.model,self.data) if enabled() else None
        from .g1_moves_npc import enabled as moves_enabled,MovesCrowd
        self.moves=MovesCrowd(self.model,self.data) if moves_enabled() else None
        from .husky_npc import enabled as husky_enabled,HuskyCrowd
        self.husky=HuskyCrowd(self.model,self.data) if husky_enabled() else None
        from .omnixtreme_npc import enabled as omni_enabled,OmniCrowd
        self.omni=OmniCrowd(self.model,self.data) if omni_enabled() else None
        self.reset()
        import os
        self.chat=None;self.chat_focus=None;self.chat_command=None
        if os.environ.get('G1_NPC_CHAT','0')=='1':
            from .npc_world_link import WorldLink
            self.chat=WorldLink()
            from .npc_catalog import build_catalog
            self.chat_entities=build_catalog(self.model,((self.hero.world_info or {}).get('district') or {}).get('residents',[]))
            self.chat_catalog=[entity.descriptor() for entity in self.chat_entities]
            from .npc_gestures import LocalGestureReference
            for row in self.walkers:
                c=row['controller']
                limits=[self.model.jnt_range[self.model.joint('npc_'+row['resident'].name+'_'+name).id] for name in self.names]
                row['chat_reference']=LocalGestureReference(row['nav'],self.names,limits)
        from .zone_activity import safe_attach_activity
        self.activity,self.activity_issue=safe_attach_activity(self)
    def reset(self):
        self.visual_talk_clocks={};self.talk_target=None
        if getattr(self,'activity',None) is not None:self.activity.reset()
        if getattr(self,'omni',None) is not None:self.omni.reset()
        if getattr(self,'husky',None) is not None:self.husky.reset()
        if getattr(self,'chat',None) is not None:
            from .npc_dialogue import Focus
            self.chat.focus=Focus(grace=3.);self.chat.observer_focus.clear();self.chat.command=None;self.chat_focus=self.chat_command=None
            for row in self.walkers:
                row['chat_reference'].initial=row['chat_reference'].target=0.
                row['chat_reference'].start=0.
        if getattr(self,"moves",None) is not None:self.moves.reset()
        if getattr(self,"microduck",None) is not None:self.microduck.reset()
        if getattr(self,"extra",None) is not None:self.extra.reset()
        for row in self.walkers:
            c=row['controller'];r=row['resident'];q=np.r_[*r.xy,.78,np.cos(r.yaw/2),0,0,np.sin(r.yaw/2),c.default]
            self.data.qpos[c.root_q:c.root_q+7]=q[:7];self.data.qpos[c.body_q]=q[7:]
            self.data.qvel[c.root_v:c.root_v+6]=0;self.data.qvel[c.body_v]=0
            self.data.ctrl[c.body_a]=0;c._reset_feedback(q);row['nav'].enter(q,self.data.time)
            row['nav'].mode=2 if r.role=='run' else 1;row['waypoint']=1;row['fallen']=False;row['distance']=0.;row['previous_xy']=np.array(r.xy);row['legs']=0
        self.boxing.reset()
        self.animate(self.data.time);mujoco.mj_forward(self.model,self.data)
    def animate(self,t):
        for r,motion,ids,bids in self.performers:
            pauses=getattr(self,'visual_talk_clocks',{})
            state=pauses.setdefault(r.name,dict(offset=0.,since=None))
            held=getattr(self,'talk_target',None)==r.name
            if held and state['since'] is None:state['since']=t
            if not held and state['since'] is not None:
                state['offset']+=t-state['since'];state['since']=None
            self.visual_talk_clocks=pauses
            phase=(state['since'] if held else t)-state['offset']
            pos,quat=self.visual_cache[id(motion)].at(phase+r.phase)
            rot=Rotation.from_euler('z',r.yaw)
            self.data.mocap_pos[ids]=rot.apply(pos[bids])+[*r.xy,0]
            self.data.mocap_quat[ids]=(rot*Rotation.from_quat(quat[bids][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
    def prepare(self,t):
        tick=time.perf_counter()
        if self.activity is not None:self.activity.update()
        self.animate(t);self.boxing.prepare(t)
        if self.chat is not None:
            from .npc_interaction import stop_target,interaction_states
            states=interaction_states(self)
            for entity in self.chat_catalog:entity['interaction']=states.get(entity['id'],{})
            from .npc_attention import candidates
            candidate,eligible=candidates(self.hero,self.chat_entities)
            observers={};self.chat_target_position=self.data.qpos[:3].copy()
            players=getattr(self.hero,'players',None)
            if players is not None:
                for i,_,heading,pitch in players.lobby.views():
                    actor=players.rows[i];c=actor['controller'];c.viewer_heading=heading;c.viewer_pitch=pitch
                    target,near=candidates(c,self.chat_entities,root_name=actor['prefix']+'pelvis')
                    observers['player_'+str(i+1)]=dict(candidate=target,eligible=near,position=self.data.qpos[c.root_q:c.root_q+3].copy())
            if time.monotonic()-self.chat.last_send >= .1:
                from .npc_identity import observations
                activity=observations(self)
                for entity in self.chat_catalog:
                    entity['observation']=activity.get(entity['id'],{})
            self.chat_focus,self.chat_command=self.chat.tick(candidate,eligible,'quest_head' if getattr(self.hero,'viewer_heading',None) is not None else 'torso',observers,catalog=self.chat_catalog)
            stop_target(self,self.chat_command)
            if self.chat_command and self.chat_command.get('observer') in observers:
                self.chat_target_position=observers[self.chat_command['observer']]['position']
        if self.extra is not None:self.extra.prepare(t)
        if self.microduck is not None:self.microduck.prepare(t)
        if self.moves is not None:self.moves.prepare(t)
        if self.husky is not None:self.husky.prepare(t)
        if self.omni is not None:self.omni.prepare(t)
        positions=[self.data.qpos[:2]]+[self.data.qpos[row['controller'].root_q:row['controller'].root_q+2] for row in self.walkers]
        if self.extra is not None:positions += [self.data.qpos[row['controller'].root_q:row['controller'].root_q+2] for row in self.extra.rows]
        for index,row in enumerate(self.walkers):
            zone=row.get('activity_zone')
            if self.activity is not None and zone and not self.activity.active(zone):continue
            local_t=self.activity.clock(zone,t) if self.activity is not None and zone else t
            c=row['controller'];r=row['resident'];nav=row['nav'];q=np.r_[self.data.qpos[c.root_q:c.root_q+7],self.data.qpos[c.body_q]]
            row['distance']+=float(np.linalg.norm(q[:2]-row['previous_xy']));row['previous_xy']=q[:2].copy()
            if not np.isfinite(q).all():raise FloatingPointError('Nonfinite NPC '+r.name)
            row['fallen']=bool(q[2]<.5)
            route=ROUTES[r.name];goal=np.array(route[row['waypoint']]);delta=goal-q[:2]
            if np.linalg.norm(delta)<.75:row['legs']+=1;row['waypoint']=(row['waypoint']+1)%len(route);delta=np.array(route[row['waypoint']])-q[:2]
            yaw=Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
            angle=np.arctan2(delta[1],delta[0]);error=np.arctan2(np.sin(angle-nav.heading),np.cos(angle-nav.heading))
            speed=1.05 if r.role=='run' else .38
            if abs(error)>.55:speed=0
            else:speed*=min(1.,np.linalg.norm(delta)/1.5)
            # Yield to the player and to neighbours. No pushing with applied forces.
            near=any(np.linalg.norm(q[:2]-p)<(1.6 if j==0 else 1.25) for j,p in enumerate(positions) if j!=index+1)
            if near or row['fallen']:speed=0
            nav.set_command([speed,0,np.clip(1.3*error,-.45,.45)],local_t)
            if self.chat is not None and self.chat_command and self.chat_command.get('npc')==r.name and r.role in ('walk','run') and not row['fallen']:
                from .npc_attention import turn_command
                row.setdefault('talk_previous_mode',nav.mode)
                nav.mode=1
                nav.set_command(turn_command(q,self.chat_target_position,yaw),local_t)
            elif 'talk_previous_mode' in row:
                nav.mode=row.pop('talk_previous_mode')
            nav.tick(q,local_t,local_t,c.dt)
            reference=nav
            if self.chat is not None:
                reference=row['chat_reference']
                speaking=bool(r.role=='walk' and self.chat_command and self.chat_command.get('npc')==r.name and self.chat_command.get('state')=='SPEAKING')
                reference.set_state(speaking,local_t)
            row['target']=c.compute_control(reference,local_t,infer=(self.tick+index)%2==0)
        self.tick+=1
        self.timings.append((time.perf_counter()-tick)*1000)
    def apply(self):
        self.boxing.apply()
        if self.extra is not None:self.extra.apply()
        if self.microduck is not None:self.microduck.apply()
        if self.moves is not None:self.moves.apply()
        if self.husky is not None:self.husky.apply()
        if self.omni is not None:self.omni.apply()
        for row in self.walkers:
            zone=row.get('activity_zone')
            if self.activity is not None and zone and not self.activity.active(zone):continue
            c=row['controller']
            self.data.ctrl[c.body_a]=np.clip((row['target']-self.data.qpos[c.body_q])*c.kp-self.data.qvel[c.body_v]*c.kd,-c.effort,c.effort)
    def activity_status(self):
        if self.activity is not None:return self.activity.status()
        if self.activity_issue:return dict(active=0,paused=0,error=self.activity_issue,zones=[])
        return None
    def status(self):
        return dict(activity=self.activity_status(),extra_residents=(self.extra.status() if self.extra else [])+(self.microduck.status() if self.microduck else [])+(self.moves.status() if self.moves else [])+(self.husky.status() if self.husky else [])+(self.omni.status() if self.omni else []),physical_boxers=len(self.boxing.rows),boxing_contact_steps=self.boxing.contact_steps,boxing_contact_duration_s=self.boxing.contact_steps*self.model.opt.timestep,boxing_peak_contact_n=self.boxing.peak_contact_n,boxers=[dict(name=r["resident"].name,fallen=r["fallen"],root_z=float(self.data.qpos[r["root_q"]+2])) for r in self.boxing.rows],physical_neighbours=len(self.walkers),motion_performers=len(self.performers),
                    update_median_ms=float(np.median(self.timings)) if self.timings else None,
                    residents=[dict(name=row['resident'].name,role=row['resident'].role,policy_device=row['controller'].device,fallen=row['fallen'],travel_m=row['distance'],completed_legs=row['legs'],xy=self.data.qpos[row['controller'].root_q:row['controller'].root_q+2].tolist()) for row in self.walkers])
    def close(self):
        if self.moves is not None:self.moves.close()
        if self.chat is not None:self.chat.close()
        for row in self.walkers:row['nav'].close()
