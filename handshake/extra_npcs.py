"""Additional physical H1 and Go2 residents, each with its own CPU policy state."""
from dataclasses import dataclass
import os
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .npc_policies import robot_xml,CpuPolicy,prepare_batch,CpuPolicyGroup

@dataclass(frozen=True)
class ExtraResident:
    name:str
    robot:str
    xy:tuple
    yaw:float
    route:tuple
    speed:float=.3

RESIDENTS=(
    ExtraResident('b2_guard','b2',(.9,34.),np.pi/2,((.9,34.),(.9,40.)),.3),
    ExtraResident('go2w_courier','go2w',(-.9,52.),np.pi/2,((-.9,52.),(-.9,60.)),.4),
    ExtraResident('lite3_south','lite3',(-.9,28.),np.pi/2,((-.9,28.),(-.9,36.)),.3),
    ExtraResident('go2_north','go2',(.9,90.),np.pi/2,((.9,90.),(.9,98.)),.3),
    ExtraResident('lite3_walker','lite3',(-.9,86.),np.pi/2,((-.9,86.),(-.9,96.)),.3),
    ExtraResident('h1_walker','h1',(1.1,62.),np.pi/2,((1.1,62.),(1.1,70.)),.3),
    ExtraResident('go2_patrol','go2',(-.9,72.),np.pi/2,((-.9,72.),(-.9,80.)),.35),
    ExtraResident('go2_companion','go2_him',(.9,82.),-np.pi/2,((.9,82.),(.9,74.)),.25),
)

# Synchronize starts and paths with the metric district layout.
from dataclasses import replace
from .district_layout import NPC_ROUTES,transform_point,PLACEMENTS
RESIDENTS=tuple(replace(r,xy=NPC_ROUTES[r.name][0],route=NPC_ROUTES[r.name],
    yaw=float(np.arctan2(NPC_ROUTES[r.name][1][1]-NPC_ROUTES[r.name][0][1],NPC_ROUTES[r.name][1][0]-NPC_ROUTES[r.name][0][0]))) for r in RESIDENTS)

def enabled():return os.environ.get('G1_EXTRA_NPCS','1')=='1'

def selected_residents():
    population=os.environ.get('G1_NPC_POPULATION','full')
    if population not in ('full','compact'):raise ValueError('G1_NPC_POPULATION must be full or compact')
    return tuple(r for r in RESIDENTS if r.name not in ('lite3_south','go2_north','go2_patrol')) if population=='full' else RESIDENTS[4:]


def attach(spec,residents=None):
    if residents is None:residents=selected_residents()
    metadata=[]
    for r in residents:
        root=robot_xml(r.robot)
        # Robot assets and actuators remain intact; only scene extras are removed.
        world=root.find('worldbody')
        for item in list(world):
            if item.tag!='body':world.remove(item)
        for section in ('keyframe','sensor'):
            for item in root.findall(section):root.remove(item)
        child=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
        frame=spec.worldbody.add_frame(name='npc_'+r.name+'_frame',pos=[*r.xy,0],quat=[np.cos(r.yaw/2),0,0,np.sin(r.yaw/2)])
        spec.attach(child,prefix='npc_'+r.name+'_',frame=frame)
        metadata.append(dict(name=r.name,role=r.robot,robot=r.robot,xy=r.xy,physical=True,policy_device='cpu'))
    from .acrobat_npcs import attach_acrobats
    metadata += attach_acrobats(spec)
    # Static model exhibit, deliberately not advertised as an RL-controlled NPC.
    root=robot_xml('h2')
    for section in ('actuator','sensor','keyframe','contact','equality','tendon'):
        for item in root.findall(section):root.remove(item)
    for parent in root.iter():
        for item in list(parent):
            if item.tag in ('joint','freejoint') or (item.tag=='geom' and item.get('group')!='1'):
                parent.remove(item)
    for geom in root.findall('.//geom'):
        geom.set('contype','0');geom.set('conaffinity','0')
    world=root.find('worldbody')
    for item in list(world):
        if item.tag!='body':world.remove(item)
    h2pos=transform_point('workshop',(-13,51,0));h2yaw=PLACEMENTS['workshop'][1]
    frame=spec.worldbody.add_frame(name='h2_exhibit_frame',pos=h2pos,quat=[np.cos(h2yaw/2),0,0,np.sin(h2yaw/2)])
    spec.attach(mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode')),prefix='h2_exhibit_',frame=frame)
    metadata.append(dict(name='h2_exhibit',role='exhibit',robot='h2',xy=h2pos[:2],physical=False,controller='none'))
    return metadata


class ExtraCrowd:
    def __init__(self,model,data,residents=None):
        if residents is None:residents=selected_residents()
        self.model=model;self.data=data;self.rows=[]
        robot_joints=[j for j in range(model.njnt) if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE and (model.body(int(model.jnt_bodyid[j])).name.startswith('npc_') or model.body(int(model.jnt_bodyid[j])).name in ('pelvis','dummy_hero'))]
        self.free_roots=model.jnt_qposadr[robot_joints]
        for r in residents:
            controller=CpuPolicy(r.robot,model,data,'npc_'+r.name+'_')
            home=model.qpos0[controller.root_q:controller.root_q+7].copy()
            home[:2]=r.xy;home[3:7]=[np.cos(r.yaw/2),0,0,np.sin(r.yaw/2)]
            self.rows.append(dict(resident=r,controller=controller,home=home,waypoint=1,fallen=False))
        self.own_roots=np.array([row['controller'].root_q for row in self.rows])
        self.activity=None
        for row in self.rows:row['activity_zone']='north_patrols' if row['resident'].xy[1]>=100 else 'extra_local_patrols'
        self.groups={name:CpuPolicyGroup([row['controller'] for row in self.rows if row['activity_zone']==name]) for name in {row['activity_zone'] for row in self.rows}}
        from .acrobat_npcs import AcrobatCrowd
        self.acrobats=AcrobatCrowd(model,data)
        self.stunt=self.acrobats.rows[0]['flip']
        self.hero=None
        self.reset()
    def reset(self):
        self.acrobats.reset()
        for row in self.rows:
            c=row['controller'];self.data.qpos[c.root_q:c.root_q+7]=row['home'];self.data.qvel[c.root_v:c.root_v+6]=0
            c.reset();row['waypoint']=1;row['fallen']=False
        for group in self.groups.values():group.sync()
    def prepare(self,t):
        self.acrobats.talk_target=getattr(self,'talk_target',None)
        self.acrobats.prepare(t)
        positions=self.data.qpos[self.free_roots[:,None]+np.array([0,1])]
        own_positions=self.data.qpos[self.own_roots[:,None]+np.array([0,1])]
        distance_squared=np.sum((own_positions[:,None,:]-positions[None,:,:])**2,axis=-1)
        near=np.any((distance_squared<1.2**2)&(self.own_roots[:,None]!=self.free_roots[None,:]),axis=1)
        requests={}
        for index,row in enumerate(self.rows):
            zone=row["activity_zone"]
            if self.activity is not None and not self.activity.active(zone):continue
            c=row['controller'];r=row['resident'];q=self.data.qpos[c.root_q:c.root_q+7]
            row['fallen']=bool(q[2]<(.65 if r.robot=='h1' else .16))
            goal=np.asarray(r.route[row['waypoint']]);delta=goal-q[:2]
            if np.linalg.norm(delta)<.6:row['waypoint']=(row['waypoint']+1)%len(r.route);delta=np.asarray(r.route[row['waypoint']])-q[:2]
            yaw=Rotation.from_quat(q[[4,5,6,3]]).as_euler('xyz')[2]
            error=np.arctan2(np.sin(np.arctan2(delta[1],delta[0])-yaw),np.cos(np.arctan2(delta[1],delta[0])-yaw))
            speed=r.speed if abs(error)<.5 else 0.
            talking=getattr(self,'talk_target',None)==r.name
            if talking:error=0.
            if row['fallen'] or near[index] or talking:speed=0.
            requests.setdefault(zone,[]).append((c,[speed,0,float(np.clip(error,-.3,.3))]))
        for zone,values in requests.items():
            prepare_batch(values,self.activity.clock(zone,t) if self.activity is not None else t)
            self.groups[zone].sync([not row['fallen'] for row in self.rows if row['activity_zone']==zone])
    def apply(self):
        self.acrobats.apply()
        for zone,group in self.groups.items():
            if self.activity is None or self.activity.active(zone):group.apply()
    def status(self):
        walkers=[dict(name=row['resident'].name,robot=row['resident'].robot,physical=True,policy_device='cpu',fallen=row['fallen'],xy=self.data.qpos[row['controller'].root_q:row['controller'].root_q+2].tolist()) for row in self.rows]
        return walkers+self.acrobats.status()
