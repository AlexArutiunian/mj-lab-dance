"""Physical browser-controlled G1 pool: shared weights, separate feedback/nav.

Only prepare/apply/reset are called by the existing physics owner. Render uses
its snapshot MjData. No network thread steps or changes the simulated state.
"""
from collections import deque
import copy
import math
import time
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def attach_players(spec, count):
    if not 1 <= count <= 4: raise ValueError('1..4 desktop players')
    from .crowd_scene import robot_root
    for i in range(count):
        root=robot_root()
        for world in root.findall('worldbody'):
            for child in list(world):
                if child.tag!='body': world.remove(child)
        for section in ('sensor','keyframe'):
            for node in root.findall(section): root.remove(node)
        for asset in root.findall('asset'):
            for node in asset.findall('texture'):
                if node.get('type')=='skybox': asset.remove(node)
        for geom in root.findall('.//geom'):
            if 'torso_link' in geom.get('mesh','') and geom.get('group')=='1':
                geom.set('rgba',('0.2 .65 .9 1' if i%2==0 else '.85 .45 .2 1'))
        child=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
        frame=spec.worldbody.add_frame(name=f'player_{i}_frame')
        spec.attach(child,prefix=f'player_{i}_',frame=frame)


class Players:
    def __init__(self,hero,lobby,asynchronous=True):
        from .sonic_navigation import Navigation,NeuralPlanner
        self.hero=hero; self.model=hero.model; self.data=hero.data; self.lobby=lobby
        self.planner=NeuralPlanner(); self.rows=[]
        names=[self.model.joint(int(self.model.dof_jntid[v])).name for v in hero.body_v]
        for i in range(len(lobby.slots)):
            prefix=f'player_{i}_'; c=copy.copy(hero); c.inspire=False; c.crowd=None; c.players=None
            root=self.model.joint(prefix+'floating_base_joint')
            c.root_q=int(root.qposadr[0]); c.root_v=int(root.dofadr[0])
            c.body_q=np.array([self.model.joint(prefix+n).qposadr[0] for n in names])
            c.body_v=np.array([self.model.joint(prefix+n).dofadr[0] for n in names])
            c.body_a=np.array([self.model.actuator(prefix+self.model.actuator(int(a)).name).id for a in hero.body_a])
            self.model.dof_armature[c.body_v]=self.model.dof_armature[hero.body_v]
            c.timings=deque(maxlen=100)
            home=np.r_[-1.3+2.6*(i%2),-4.5-2*(i//2),.78,math.cos(math.pi/4),0,0,math.sin(math.pi/4),c.default]
            self.rows.append(dict(controller=c,nav=Navigation(self.planner,asynchronous=asynchronous),home=home,
                                  prefix=prefix,target=c.default.copy(),low_time=0.,fallen=False))
        self.reset()

    def pose(self,row):
        c=row['controller']; return np.r_[self.data.qpos[c.root_q:c.root_q+7],self.data.qpos[c.body_q]]

    def reset_one(self,row):
        """Explicit player reset only; no clock, other robot or object changes."""
        c=row['controller']; q=row['home']; root=self.model.body(row['prefix']+'pelvis').id
        bodies=self.model.body_rootid==root; dofs=bodies[self.model.dof_bodyid]
        self.data.qpos[c.root_q:c.root_q+7]=q[:7];self.data.qpos[c.body_q]=q[7:]
        self.data.qvel[dofs]=0;self.data.qacc[dofs]=0;self.data.qacc_warmstart[dofs]=0
        self.data.qfrc_applied[dofs]=0;self.data.xfrc_applied[bodies]=0;self.data.ctrl[c.body_a]=0
        c._reset_feedback(q);row['nav'].enter(q,time.monotonic());row['nav'].mode=1
        row['target']=c.default.copy();row['fallen']=False;row['low_time']=0.
        row['navigation_started']=False
        mujoco.mj_forward(self.model,self.data)

    def reset(self):
        for row in self.rows:self.reset_one(row)

    def prepare(self,t):
        now=time.monotonic()
        for i,row in enumerate(self.rows):
            cmd=self.lobby.command(i)
            if cmd['reset']:self.reset_one(row)
            c=row['controller'];nav=row['nav'];q=self.pose(row);keys=cmd['keys']
            low=q[2]<.35 and self.data.xpos[self.model.body(row['prefix']+'torso_link').id,2]<.30
            row['low_time']=row['low_time']+c.dt if low else 0.
            row['fallen']=row['low_time']>=.5
            forward=int(bool(keys & {'KeyW','ArrowUp'}))-int(bool(keys & {'KeyS','ArrowDown'}))
            side=int(bool(keys & {'KeyA','ArrowLeft'}))-int(bool(keys & {'KeyD','ArrowRight'}))
            run=bool(keys & {'ShiftLeft','ShiftRight'}) and forward>0
            nav.mode=2 if run else 1
            # View yaw drives a bounded heading command; no root pose writes.
            error=math.remainder(cmd['yaw']-nav.heading,2*math.pi)
            turn=float(np.clip(1.6*error,-.65,.65)) if cmd['active'] else 0.
            movement=np.array([forward*(1.8 if run else .7),side*.4],float)
            if forward and side:movement/=math.sqrt(2)
            if row['fallen']:movement[:]=0;turn=0
            if cmd['occupied'] and not row['navigation_started']:
                # The avatar has remained under full-rate SONIC feedback. Start
                # only its reference planner when someone actually joins.
                nav.enter(q,now);row['navigation_started']=True
            nav.set_command([*movement,turn],now)
            if row['navigation_started']:nav.tick(q,t,now,c.dt)
            row['target']=c.compute_control(nav,t)

    def apply(self):
        for row in self.rows:
            c=row['controller']
            self.data.ctrl[c.body_a]=np.clip((row['target']-self.data.qpos[c.body_q])*c.kp-self.data.qvel[c.body_v]*c.kd,-c.effort,c.effort)

    def close(self):
        for row in self.rows:row['nav'].close()

    def status(self):
        active={i for i,*_ in self.lobby.views()}
        return [dict(player=i+1,connected=i in active,xy=self.pose(row)[:2].tolist(),
                     reference_mode='navigation' if row['navigation_started'] else 'standing_reference',
                     fallen=row['fallen'],navigation_mode=row['nav'].mode,
                     planner_error=row['nav'].error,
                     speed=float(np.linalg.norm(self.data.qvel[row['controller'].root_v:row['controller'].root_v+2])))
                for i,row in enumerate(self.rows)]


class SceneGeomHider:
    """Hide a few visual geoms without scanning the entire city every frame."""
    def __init__(self,ids):self.ids=frozenset(map(int,ids));self.cached=None;self.count=-1
    def hide(self,scene):
        valid=self.cached is not None and self.count==scene.ngeom and len(self.cached)==len(self.ids)
        if valid:
            valid=all(scene.geoms[index].objtype==mujoco.mjtObj.mjOBJ_GEOM and scene.geoms[index].objid==gid for gid,index in self.cached.items())
        if not valid:
            self.cached={g.objid:index for index,g in enumerate(scene.geoms[:scene.ngeom]) if g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid in self.ids}
            self.count=scene.ngeom
        for index in self.cached.values():scene.geoms[index].rgba[3]=0


class PlayerRenderer:
    def __init__(self,players,width=960,height=540):
        self.players=players;self.lobby=players.lobby;self.width=width;self.height=height
        model=players.model
        model.vis.global_.offwidth=max(model.vis.global_.offwidth,width)
        model.vis.global_.offheight=max(model.vis.global_.offheight,height)
        self.renderer=mujoco.Renderer(model,height=height,width=width)
        self.camera=mujoco.MjvCamera();self.option=mujoco.MjvOption()
        self.option.geomgroup[0]=0;self.option.geomgroup[3:5]=0;self.option.geomgroup[5]=1
        head_meshes={i for i in range(model.nmesh) if model.mesh(i).name.endswith('head_link')}
        self.head_hiders=[]
        for row in players.rows:
            root=model.body(row['prefix']+'pelvis').id
            ids=[i for i in range(model.ngeom) if model.geom_type[i]==mujoco.mjtGeom.mjGEOM_MESH
                 and model.geom_dataid[i] in head_meshes and model.body_rootid[model.geom_bodyid[i]]==root
                 and self.option.geomgroup[model.geom_group[i]]]
            self.head_hiders.append(SceneGeomHider(ids))
        self.last=0.

    def render(self,data,state,fps=15):
        import cv2
        from .world_scene import fpv_camera,keep_camera_inside_room
        now=time.monotonic()
        if now-self.last<1/fps:return
        self.last=now;model=self.players.model
        for i,view,yaw,pitch in self.lobby.views():
            row=self.players.rows[i];prefix=row['prefix'];body=model.body(prefix+'torso_link').id
            self.camera.lookat[:]=data.xpos[body]
            self.camera.azimuth=np.degrees(yaw);self.camera.elevation=-18-np.degrees(pitch)*.5;self.camera.distance=3.1
            self.renderer.update_scene(data,camera=self.camera,scene_option=self.option)
            if view=='first':
                fpv_camera(self.renderer.scene,model,data,self.width,self.height,(yaw,pitch),body_name=prefix+'torso_link')
                # Only this avatar's visual head; never alter model/collision masks.
                self.head_hiders[i].hide(self.renderer.scene)
            elif keep_camera_inside_room(model,data,self.camera,self.renderer.scene,root_name=prefix+'pelvis'):
                self.renderer.update_scene(data,camera=self.camera,scene_option=self.option)
            from .zone_activity import publish_camera
            publish_camera(self.players.hero,'player_'+str(i+1),self.renderer.scene)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
            rgb=self.renderer.render()
            ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,82])
            if not ok:continue
            c=row['controller'];root=c.root_q
            player_states=state.get('players') or []
            fallen=player_states[i]['fallen'] if len(player_states)>i else bool(data.qpos[root+2]<.35 and data.xpos[body,2]<.30)
            status=dict(hz=state.get('hz',0),realtime_factor=state.get('hz',0)*.02,
                        paused=bool(state.get('paused',False)),fallen=fallen,
                        speed=float(np.linalg.norm(data.qvel[c.root_v:c.root_v+2])))
            self.lobby.publish(i,jpeg.tobytes(),status)
    def close(self):self.renderer.close()
