"""Optional physical HUSKY rider/board in the common city, at 50 Hz.

Motor targets come from the pinned policy. Wheels are passive. Route steering
changes the command/reference frame only, never free-joint state or forces.
"""
import os,xml.etree.ElementTree as ET
import mujoco,numpy as np
from .husky_controller import Husky,model as source_model
from .prepare_husky import verify,ROOT
from .check_husky_circle import circle_command,yaw

PREFIX='npc_husky_'
from .district_layout import RESERVES
CENTER=np.array(RESERVES['skate_ice']['center'],float)
RADIUS=10.5
LOOKAHEAD=10.


def enabled():return os.environ.get('G1_HUSKY_NPC','0')=='1'


def attach(spec):
    path=verify('test_scene/mjlab_scene.xml');root=ET.parse(path).getroot()
    meshdir=(path.parent/root.find('compiler').get('meshdir')).resolve()
    root.find('compiler').set('meshdir',str(meshdir))
    for mesh in root.findall('asset/mesh'):
        p=meshdir/mesh.get('file');verify(str(p.relative_to(ROOT)));mesh.set('file',str(p))
    world=root.find('worldbody')
    for el in list(world):
        if el.tag!='body' or el.get('name')=='terrain':world.remove(el)
    for el in root.findall('keyframe'):root.remove(el)
    child=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    # Source collision/visual groups are 3/2; change visibility only.
    for geom in child.geoms:
        if geom.group==3:geom.group=0
        elif geom.group==2:geom.group=1
        elif geom.name.startswith('skateboard/') and geom.group==0:geom.group=1
    spec.attach(child,prefix=PREFIX,frame=spec.worldbody.add_frame(name='husky_frame'))
    return [dict(name='husky_skater',robot='husky',role='skate',physical=True,xy=CENTER.tolist(),policy_device='cpu')]


def add_track(spec):
    # Mark a broad circular skating lane. Visual markings are not propulsion.
    for radius in (9.,13.8):
        for k,a in enumerate(np.linspace(0,2*np.pi,64,endpoint=False)):
            spec.worldbody.add_geom(name=f'husky_lane_{radius}_{k}',type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[CENTER[0]+radius*np.cos(a),CENTER[1]+radius*np.sin(a),.014],
                quat=[np.cos((a+np.pi/2)/2),0,0,np.sin((a+np.pi/2)/2)],
                size=[radius*np.pi/64,.035,.002],rgba=[.95,.75,.22,1],group=2,contype=0,conaffinity=0)


class HuskyCrowd:
    def __init__(self,m,d):
        self.m=m;self.d=d;self.native=source_model(.004)
        self.c=Husky(m,d,brake='hold-zero',prefix=PREFIX)
        self.qmap=[];self.vmap=[]
        for j in range(self.native.njnt):
            target=m.joint(PREFIX+self.native.joint(j).name);free=self.native.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE
            self.qmap.extend(range(int(target.qposadr[0]),int(target.qposadr[0])+(7 if free else 1)))
            self.vmap.extend(range(int(target.dofadr[0]),int(target.dofadr[0])+(6 if free else 1)))
        self.qmap=np.array(self.qmap);self.vmap=np.array(self.vmap)
        self.failed=False;self.fallen=False;self.reason='';self.reset()
    def reset(self):
        self.d.qpos[self.qmap]=self.native.key_qpos[0]
        native_board=self.native.joint('skateboard/floating_base_joint_skateboard').qposadr[0]
        offset=CENTER-np.array([0.,RADIUS])-self.native.key_qpos[0,int(native_board):int(native_board)+2]
        for root in (self.c.rq,self.c.bq):self.d.qpos[root:root+2]+=offset
        self.d.qvel[self.vmap]=0;self.d.qacc_warmstart[self.vmap]=0
        self.d.qfrc_applied[self.vmap]=0
        self.c=Husky(self.m,self.d,brake='hold-zero',prefix=PREFIX)
        self.c.apply();self.failed=False;self.fallen=False;self.reason='';self.low=0.;self.max_radius=0.
        self.previous=None;self.angle_sum=0.;self.contact_s=0.;self.wheel_force=0.;self.ticks=0
        mujoco.mj_forward(self.m,self.d)
    def prepare(self,t):
        c=self.c;position=self.d.qpos[c.bq:c.bq+2];board_yaw=yaw(self.d.qpos[c.bq+3:c.bq+7])
        command,angle=circle_command(position,board_yaw,CENTER,RADIUS,LOOKAHEAD)
        radius=float(np.linalg.norm(position-CENTER));self.max_radius=max(self.max_radius,radius)
        self.low=self.low+.02 if self.d.qpos[c.rq+2]<.35 else 0.
        self.fallen=self.low>=.5
        if radius>13.4:self.failed=True;self.reason='Boundary: braking, explicit reset required'
        if self.fallen:self.failed=True;self.reason='Rider fell: explicit reset required'
        if self.previous is not None:self.angle_sum+=float((angle-self.previous+np.pi)%(2*np.pi)-np.pi)
        self.previous=angle
        if not self.fallen:c.prepare(0. if self.failed else .8,command,frame_yaw=board_yaw)
        # Contact sampling here is once per control tick, not every substep.
        pairs=self.m.body_rootid[self.m.geom_bodyid[self.d.contact.geom]]
        self.contact_s+=.02*bool((((pairs[:,0]==c.robot)&(pairs[:,1]==c.board))|((pairs[:,0]==c.board)&(pairs[:,1]==c.robot))).any())
        self.wheel_force=max(self.wheel_force,float(np.max(abs(self.d.actuator_force[c.wheels]))));self.ticks+=1
    def apply(self):self.c.apply()
    def status(self):
        return [dict(name='husky_skater',robot='husky',physical=True,policy_device='cpu',skill='skateboard_circle',
                     xy=self.d.qpos[self.c.rq:self.c.rq+2].tolist(),fallen=self.fallen,failed=self.failed,reason=self.reason,
                     laps=self.angle_sum/(2*np.pi),max_radius_m=self.max_radius,contact_sample_s=self.contact_s,
                     wheel_drive_force_max=self.wheel_force)]
