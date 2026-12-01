"""Four physical Go2 demo lanes: flip, settle, walk home, repeat. Simulation only.

The return controller is a separate published Go2 locomotion policy. No qpos
resets, body forces or scripted flight between attempts. Integration untested.
"""
import os
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .backflip_npc import robot_xml,BackflipPolicy,DEFAULT
from .npc_policies import CpuPolicy


def lanes():
    from .district_layout import ACROBAT_LANES
    rows=list(ACROBAT_LANES)
    return rows[:1] if os.environ.get('G1_NPC_POPULATION','full')=='compact' else rows


def attach_acrobats(spec):
    result=[]
    for index,(name,xy) in enumerate(lanes()):
        root=robot_xml();world=root.find('worldbody')
        for item in list(world):
            if item.tag!='body':world.remove(item)
        child=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
        collisions=[g.name for g in child.geoms if g.name and (g.contype or g.conaffinity)]
        frame=spec.worldbody.add_frame(name=name+'_frame',pos=[*xy,0],quat=[np.sqrt(.5),0,0,np.sqrt(.5)])
        spec.attach(child,prefix='npc_'+name+'_',frame=frame)
        if any(g.name=='floor' for g in spec.geoms):
            for geom in collisions:
                spec.add_pair(geomname1='floor',geomname2='npc_'+name+'_'+geom,condim=3,friction=[1,1,0,0,0],solref=[.02,1],solimp=[.82,.95,.001,.5,2])
        spec.worldbody.add_geom(name=name+'_mat',type=mujoco.mjtGeom.mjGEOM_BOX,
                               pos=[xy[0],xy[1]-.8,.008],size=[.8,2,.008],
                               contype=0,conaffinity=0,rgba=[.13+.03*index,.24,.31,1])
        result.append(dict(name=name,role='backflip',robot='go2_backflip',xy=xy,physical=True,policy_device='cpu'))
    return result


class AcrobatCrowd:
    def __init__(self,model,data):
        self.model=model;self.data=data;self.rows=[]
        for index,(name,xy) in enumerate(lanes()):
            prefix='npc_'+name+'_';flip=BackflipPolicy(model,data,prefix)
            walk=CpuPolicy('go2',model,data,prefix,root_name_override='base')
            home=model.qpos0[flip.root_q:flip.root_q+7].copy();home[:2]=xy;home[2]=.32
            self.rows.append(dict(name=name,flip=flip,walk=walk,home=home,index=index))
        self.reset()
    def reset(self):
        for row in self.rows:
            row.pop('talk_since',None)
            c=row['flip'];w=row['walk'];self.data.qpos[c.root_q:c.root_q+7]=row['home']
            self.data.qpos[c.qa]=DEFAULT;self.data.qvel[c.root_v:c.root_v+6]=0;self.data.qvel[c.va]=0
            c.reset();w.reset_feedback();row.update(mode='rest',next_flip=self.data.time+2+row['index']*2.5,return_started=None,blocked_since=None,landings=[])
        mujoco.mj_forward(self.model,self.data)
    def prepare(self,t):
        player=self.data.qpos[:2]
        for row in self.rows:
            c=row['flip'];w=row['walk'];q=self.data.qpos[c.root_q:c.root_q+7]
            if row.get('talk_since') is not None and getattr(self,'talk_target',None)!=row['name']:
                held=t-row.pop('talk_since')
                row['next_flip']+=held
                if row.get('return_started') is not None:row['return_started']+=held
            rot=Rotation.from_quat(q[[4,5,6,3]]);tilt=np.arccos(np.clip(rot.as_matrix()[2,2],-1,1))
            # Remain passive after a failed landing rather than teleporting home.
            if q[2]<.16 or (tilt>1.2 and (c.started is None or t-c.started>3)):
                row['mode']='fallen'
            if row['mode']=='flip' and t-c.started>3 and c.ready():
                row['landings'].append(c.attempt_result())
                row['mode']='return';row['return_started']=t;w.reset_feedback()
            if getattr(self,'talk_target',None)==row['name'] and row['mode'] not in ('flip','fallen'):
                row.setdefault('talk_since',t)
                w.prepare(t,[0,0,0])
                continue
            if row['mode']=='return':
                delta=row['home'][:2]-q[:2];distance=np.linalg.norm(delta)
                yaw=rot.as_euler('xyz')[2];goal_yaw=np.arctan2(delta[1],delta[0]) if distance>.15 else np.pi/2
                error=np.arctan2(np.sin(goal_yaw-yaw),np.cos(goal_yaw-yaw))
                blocked=np.linalg.norm(q[:2]-player)<1.5
                speed=min(.25,distance*.7) if abs(error)<.5 and distance>.15 and not blocked else 0.
                w.prepare(t,[speed,0,float(np.clip(error,-.4,.4))])
                if distance<.2 and abs(error)<.15 and np.linalg.norm(self.data.qvel[c.root_v:c.root_v+3])<.12:
                    row['mode']='rest';row['next_flip']=t+3
                elif t-row['return_started']>25:row['mode']='blocked'
            elif row['mode']=='rest':
                w.prepare(t,[0,0,0])
                # Each lane starts on a fixed offset, then repeats after walking back.
                if t>=row['next_flip'] and c.ready() and np.linalg.norm(q[:2]-player)>2.:
                    if c.trigger(t):row['mode']='flip'
            elif row['mode']=='flip':
                if t-c.started>8:
                    row['mode']='blocked';w.reset_feedback();w.prepare(t,[0,0,0])
                else:c.prepare(t)
            elif row['mode']=='blocked':w.prepare(t,[0,0,0])
    def apply(self):
        for row in self.rows:
            if row['mode']=='flip':row['flip'].apply()
            elif row['mode']=='fallen':
                c=row['walk'];self.data.ctrl[c.aids]=np.clip(-c.kd*self.data.qvel[c.va],-c.effort,c.effort)/c.gear
            else:row['walk'].apply()
    def status(self):
        result=[]
        for row in self.rows:
            c=row['flip'];result.append(dict(name=row['name'],robot='go2_backflip',physical=True,policy_device='cpu',mode=row['mode'],attempts=c.attempts,success=bool(row['landings'] and row['landings'][-1]['success']),landings=list(row['landings']),fallen=row['mode']=='fallen',xy=self.data.qpos[c.root_q:c.root_q+2].tolist(),cycle='flip / walk home / rest'))
        return result
