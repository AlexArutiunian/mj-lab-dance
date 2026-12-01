"""Explicit, reversible simulation pause for isolated venue actors (MuJoCo 3.5).

Positions never change here. Paused momentum is stored outside the sleeping
representation and restored before control/physics resumes. This is a declared
simulation pause, not physical balance assistance or a replacement for a skill.
"""
from dataclasses import dataclass
import time
import mujoco
import numpy as np


def publish_camera(hero,name,scene):
    """Immutable render-to-physics mailbox; never touch physical mjData."""
    position=np.mean([camera.pos.copy() for camera in scene.camera],axis=0)
    hero.zone_camera_views={**getattr(hero,'zone_camera_views',{}),name:(time.monotonic(),position,np.mean([camera.forward.copy() for camera in scene.camera],axis=0))}


def sync_sleep(model,data):
    """Refresh public sleep-index arrays, matching MuJoCo 3.5 mj_updateSleep."""
    data.tree_awake[:]=data.tree_asleep<0
    data.ntree_awake=int(data.tree_awake.sum())
    tree=model.body_treeid
    data.body_awake[:]=-1
    moving=tree>=0
    data.body_awake[moving]=data.tree_awake[tree[moving]]
    mocap=model.body_mocapid[model.body_rootid]>=0
    data.body_awake[~moving & mocap]=1
    ids=np.flatnonzero(data.body_awake!=0)
    data.body_awake_ind[:len(ids)]=ids;data.nbody_awake=len(ids)
    ids=np.flatnonzero((np.arange(model.nbody)>0)&(data.body_awake[model.body_parentid]!=0))
    data.parent_awake_ind[:len(ids)]=ids;data.nparent_awake=len(ids)
    ids=np.flatnonzero((model.dof_treeid>=0)&(data.body_awake[model.dof_bodyid]==1))
    data.dof_awake_ind[:len(ids)]=ids;data.nv_awake=len(ids)


@dataclass
class Zone:
    name:str
    trees:np.ndarray
    bodies:np.ndarray
    geoms:np.ndarray
    q:np.ndarray
    v:np.ndarray
    policy:np.ndarray
    paused:bool=False
    offset:float=0.
    since:float=0.
    hidden_since:float|None=None
    hold_until:float=0.
    reason:str='active'
    snapshot:dict|None=None
    pauses:int=0
    wakes:int=0


class Activity:
    def __init__(self,hero,near=12.,far=18.,hidden_delay=2.):
        if mujoco.__version__!='3.5.0':raise RuntimeError('Zone pause requires validated MuJoCo 3.5.0')
        self.hero=hero;self.m=hero.model;self.d=hero.data
        if not (self.m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP)):
            raise RuntimeError('Model must enable sleep before mjData creation')
        import os
        self.simulation_distance=float(os.environ.get('G1_NPC_SIM_DISTANCE','0'))
        if self.simulation_distance and self.simulation_distance<far:raise ValueError('NPC simulation distance must be zero or >= far wake radius')
        self.near=near;self.far=far;self.hidden_delay=hidden_delay
        self.zones={};self.aliases={};self.last_check=-np.inf;self.error=None;self.check_ms=0.
        self.dynamic=np.flatnonzero(self.m.body_treeid>=0)
        self.geom_tree=self.m.body_treeid[self.m.geom_bodyid]
        self.collision=(self.m.geom_contype!=0)|(self.m.geom_conaffinity!=0)
        self.dynamic_collision=np.flatnonzero(self.collision & (self.geom_tree>=0))
        self._sweep_time=None
    def add(self,name,prefixes):
        m=self.m
        bodies=np.array([i for i in range(m.nbody) if m.body(i).name.startswith(tuple(prefixes))],int)
        trees=np.unique(m.body_treeid[bodies]);trees=trees[trees>=0]
        if not len(trees):raise ValueError('No dynamic trees for '+name)
        if any(np.intersect1d(trees,z.trees).size for z in self.zones.values()):raise ValueError('Overlapping zones')
        bodies=np.flatnonzero(np.isin(m.body_treeid,trees))
        geoms=np.flatnonzero(np.isin(m.geom_bodyid,bodies))
        v=np.flatnonzero(np.isin(m.dof_treeid,trees))
        joints=np.flatnonzero(np.isin(m.body_treeid[m.jnt_bodyid],trees));q=[]
        for j in joints:
            count=7 if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE else 4 if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_BALL else 1
            q.extend(range(m.jnt_qposadr[j],m.jnt_qposadr[j]+count))
        # Stateful actuators, plugins and cross-tree tendons require a separate adapter.
        if m.ntendon or m.nplugin or m.nflex:raise ValueError('Zone pause does not support tendons/plugins/flex')
        for kind,first,second in zip(m.eq_type,m.eq_obj1id,m.eq_obj2id):
            if kind in (mujoco.mjtEq.mjEQ_CONNECT,mujoco.mjtEq.mjEQ_WELD):
                links=[int(m.body_treeid[i]) if i>=0 else -1 for i in (first,second)]
            elif kind==mujoco.mjtEq.mjEQ_JOINT:
                links=[int(m.body_treeid[m.jnt_bodyid[i]]) if i>=0 else -1 for i in (first,second)]
            else:raise ValueError('Unsupported equality in zone-enabled model')
            if any(t in trees for t in links) and any(t>=0 and t not in trees for t in links):
                raise ValueError('Zone has an equality connection to another tree')
        if m.na or m.nhistory:raise ValueError('Zone pause does not support actuator/sensor history')
        z=Zone(name,trees,bodies,geoms,np.array(q,int),v,m.tree_sleep_policy[trees].copy())
        z.other=np.flatnonzero(self.collision & (self.geom_tree>=0) & ~np.isin(self.geom_tree,z.trees))
        self.zones[name]=z;return z
    def bind(self,actor,zone,owner):
        self.aliases[actor]=zone
        prepare,apply=owner.prepare,owner.apply
        def gated_prepare(t):
            if self.active(zone):return prepare(self.clock(zone,t))
        def gated_apply():
            if self.active(zone):return apply()
        owner.prepare=gated_prepare;owner.apply=gated_apply
    def rebind(self,actor,owner):
        zone=self.aliases[actor]
        if hasattr(owner,'start'):owner.start=self.clock(zone,self.d.time)
        self.bind(actor,zone,owner)
    def request(self,actor):
        if actor in self.aliases:self.wake(self.aliases[actor],'explicit skill selection',hold=5.)
    def active(self,name):return not self.zones[name].paused
    def clock(self,name,t):
        z=self.zones[name];return (z.since if z.paused else t)-z.offset
    def suspend(self,name):
        z=self.zones[name];d=self.d;m=self.m
        if z.paused or not self.isolated(z):return
        if np.any(d.qfrc_applied[z.v]) or np.any(d.xfrc_applied[z.bodies]):return
        # Synchronize latent position/velocity quantities before creating an island.
        mujoco.mj_forward(m,d)
        z.snapshot=dict(q=d.qpos[z.q].copy(),v=d.qvel[z.v].copy(),acc=d.qacc[z.v].copy(),warm=d.qacc_warmstart[z.v].copy())
        z.since=float(d.time);z.paused=True;z.pauses+=1;z.reason='hidden isolated area'
        d.qvel[z.v]=0;d.qacc[z.v]=0
        m.tree_sleep_policy[z.trees]=int(mujoco.mjtSleepPolicy.mjSLEEP_ALLOWED)
        for i,t in enumerate(z.trees):d.tree_asleep[t]=z.trees[(i+1)%len(z.trees)]
        sync_sleep(m,d)
    def wake(self,name,reason='observer nearby',hold=0.,discard=False):
        z=self.zones[name];d=self.d;m=self.m
        z.hold_until=max(z.hold_until,float(d.time)+hold);z.hidden_since=None;z.reason=reason
        if not z.paused:return
        unchanged=np.array_equal(d.qpos[z.q],z.snapshot['q'])
        if unchanged and not discard:
            d.qvel[z.v]=z.snapshot['v'];d.qacc[z.v]=z.snapshot['acc'];d.qacc_warmstart[z.v]=z.snapshot['warm']
        z.offset+=float(d.time)-z.since;z.paused=False;z.wakes+=1;z.snapshot=None
        m.tree_sleep_policy[z.trees]=z.policy
        d.tree_asleep[z.trees]=-(1+mujoco.mjMINAWAKE)
        sync_sleep(m,d);mujoco.mj_forward(m,d);self._sweep_time=None
    def reset(self):
        self.error=None;self.last_check=-np.inf
        for name,z in self.zones.items():
            self.wake(name,'explicit reset',discard=True)
            z.offset=0.;z.hidden_since=None;z.hold_until=0.
    def bounds(self,z):
        # Bounding spheres enclose the complete robot, not only its root.
        r=self.m.geom_rbound[z.geoms,None];p=self.d.geom_xpos[z.geoms]
        return np.min(p-r,axis=0),np.max(p+r,axis=0)
    def in_view(self,z,eye):
        # Enclosing sphere and a conservative 160-degree cone. Actual rendered
        # camera FOV is narrower; the extra margin allows head-turn wakeup.
        records=getattr(self.hero,'zone_camera_views',{})
        for record in records.values():
            if len(record)<3 or not np.array_equal(record[1],eye):continue
            direction=np.asarray(record[2],float);norm=np.linalg.norm(direction)
            if norm<1e-8:return True
            lo,hi=self.bounds(z);delta=(lo+hi)/2-eye
            distance=np.linalg.norm(delta);radius=np.linalg.norm(hi-lo)/2
            if distance<=radius:return True
            cosine=np.clip(np.dot(delta,direction)/(distance*norm),-1,1)
            return np.arccos(cosine)<=np.deg2rad(80)+np.arcsin(min(1.,radius/distance))
        return True
    def observers(self):
        h=self.hero;now=time.monotonic();views=getattr(h,'zone_camera_views',{})
        def camera(name):
            record=views.get(name)
            return record[1].copy() if record is not None and now-record[0]<.5 else None
        root=self.m.body('pelvis').id;q=getattr(h,'root_q',0)
        result=[]
        if not any(camera(name) is not None for name in ('third','fpv')):result.append((self.d.qpos[q:q+3]+[0,0,.55],root))
        for name in ('third','fpv'):
            position=camera(name)
            if position is not None:result.append((position,root))
        players=getattr(h,'players',None)
        if players:
            for i,_,_,_ in players.lobby.views():
                row=players.rows[i];c=row['controller'];body=self.m.body(row['prefix']+'pelvis').id
                position=camera('player_'+str(i+1))
                result.append((position if position is not None else self.d.qpos[c.root_q:c.root_q+3]+[0,0,.55],body))
        return result
    def visible(self,z,observers):
        from .npc_attention import visible
        lo,hi=self.bounds(z);points=[(lo+hi)/2]
        points.extend(np.array([x,y,v]) for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for v in (max(.15,lo[2]),hi[2]))
        # Also sample visual geometry centres so windows/doors are conservative.
        points.extend(self.d.geom_xpos[g] for g in z.geoms if self.m.geom_group[g] in (1,2))
        bodies=frozenset(map(int,z.bodies))
        return any(visible(self.m,self.d,eye,p,root,bodies) for eye,root in observers if self.in_view(z,eye) for p in points)
    def isolated(self,z):
        m=self.m;d=self.d;lo,hi=self.bounds(z)
        # An exterior moving body, even another NPC or a thrown prop, keeps the
        # area active. Conservative swept spheres include one full control tick.
        other=z.other
        if len(other):
            p=d.geom_xpos[other];r=m.geom_rbound[other]
            if not getattr(self,'_sweep_in_update',False) or self._sweep_time!=d.time:
                geoms=self.dynamic_collision;body=m.geom_bodyid[geoms];omega=d.cvel[body,:3]
                velocity=d.cvel[body,3:]+np.cross(omega,d.geom_xpos[geoms]-d.subtree_com[m.body_rootid[body]])
                self._sweep_speed=np.zeros(m.ngeom)
                self._sweep_speed[geoms]=np.linalg.norm(velocity,axis=1)+np.linalg.norm(omega,axis=1)*m.geom_rbound[geoms]
                self._sweep_time=d.time
            speed=self._sweep_speed[other]
            margin=2.+.04*speed
            dist=np.linalg.norm(np.maximum(np.maximum(lo-p,p-hi),0),axis=1)-r
            if np.any(dist<margin):return False
        return True
    def update(self):
        self._sweep_in_update=True
        try:return self._update()
        finally:self._sweep_in_update=False
    def _update(self):
        if self.error:return
        self._sweep_time=None
        begin=time.perf_counter();now=float(self.d.time)
        # Detect external perturbation/reset without ever overwriting new qpos.
        for name,z in self.zones.items():
            if z.paused and (np.any(self.d.tree_asleep[z.trees]<0) or not np.array_equal(self.d.qpos[z.q],z.snapshot['q'])):
                self.error='Unexpected native wake/reset: '+name+'; zones remain active until hard reset'
                for other in self.zones:self.wake(other,'external wake fallback',hold=3.)
                return
            if z.paused and np.any(self.d.qvel[z.v]):
                changed=self.d.qvel[z.v].copy();mask=changed!=0
                self.wake(name,'external velocity perturbation',hold=3.)
                values=self.d.qvel[z.v].copy();values[mask]=changed[mask];self.d.qvel[z.v]=values
                mujoco.mj_forward(self.m,self.d)
            if z.paused and (np.any(self.d.qfrc_applied[z.v]) or np.any(self.d.xfrc_applied[z.bodies])):
                self.wake(name,'external applied force',hold=3.)
        observers=self.observers()
        for name,z in self.zones.items():
            lo,hi=self.bounds(z)
            distance=min(np.linalg.norm(np.maximum(np.maximum(lo-eye,eye-hi),0)[:2]) for eye,_ in observers)
            if distance<self.near or not self.isolated(z) or now<z.hold_until:
                self.wake(name,'proximity/contact guard')
        # Large camera turns must wake a newly visible island on the next
        # physics tick, rather than waiting for the normal 4 Hz occlusion scan.
        directions={name:np.asarray(record[2],float) for name,record in getattr(self.hero,'zone_camera_views',{}).items() if len(record)>=3}
        previous=getattr(self,'checked_directions',{})
        turned=any(name not in previous or np.dot(v,previous[name])<.985*np.linalg.norm(v)*np.linalg.norm(previous[name]) for name,v in directions.items())
        if now-self.last_check<.25 and not turned:return
        self.checked_directions={k:v.copy() for k,v in directions.items()}
        self.last_check=now
        for name,z in self.zones.items():
            lo,hi=self.bounds(z)
            distance=min(np.linalg.norm(np.maximum(np.maximum(lo-eye,eye-hi),0)[:2]) for eye,_ in observers)
            if not z.paused and (distance<self.far or not self.isolated(z) or now<z.hold_until):
                z.hidden_since=None;continue
            distant=bool(self.simulation_distance and distance>self.simulation_distance)
            if not distant and self.visible(z,observers):self.wake(name,'visible from player cameras');continue
            if z.paused:continue
            if distance<self.far or not self.isolated(z) or now<z.hold_until:z.hidden_since=None;continue
            if z.hidden_since is None:z.hidden_since=now
            elif now-z.hidden_since>=self.hidden_delay:
                self.suspend(name)
                if distant and z.paused:z.reason='distant simulation paused'
        self.check_ms=(time.perf_counter()-begin)*1000
    def status(self):
        return dict(simulation_distance_m=self.simulation_distance,active=sum(not z.paused for z in self.zones.values()),paused=sum(z.paused for z in self.zones.values()),error=self.error,
                    zones=[dict(name=z.name,paused=z.paused,reason=z.reason,local_time=self.clock(z.name,self.d.time),pauses=z.pauses,wakes=z.wakes) for z in self.zones.values()])


def attach_activity(crowd):
    """Pause isolated venues and qualified SONIC patrols outside all views."""
    import os
    if os.environ.get('G1_ZONE_ACTIVITY','0')!='1':return None
    a=Activity(crowd.hero)
    bindings=[]
    gym=['npc_'+r['resident'].name+'_' for r in crowd.boxing.rows]
    if crowd.moves is not None:gym += ['npc_'+c.name+'_' for c in crowd.moves.rows if c.name=='moves_gym']
    if gym:
        if any(crowd.model.body(i).name=='gym_bag' for i in range(crowd.model.nbody)):gym.append('gym_bag')
        a.add('gym',gym)
        if crowd.boxing.rows:bindings.append(('boxing','gym',crowd.boxing))
    if crowd.moves is not None:
        dance=[c for c in crowd.moves.rows if 'dancer' in c.name]
        if dance:a.add('dance_studio',['npc_'+c.name+'_' for c in dance])
        for c in crowd.moves.rows:
            zone='gym' if c.name=='moves_gym' else 'dance_studio' if 'dancer' in c.name else c.name
            if zone not in a.zones:a.add(zone,['npc_'+c.name+'_'])
            bindings.append((c.name,zone,c))
    if crowd.microduck is not None:
        a.add('microduck_park',['npc_'+c.name+'_' for c in crowd.microduck.rows])
        bindings.extend((c.name,'microduck_park',c) for c in crowd.microduck.rows)
    if crowd.husky is not None:
        from .husky_npc import PREFIX
        a.add('skate_park',[PREFIX]);bindings.append(('husky_skater','skate_park',crowd.husky))
    regional={}
    for row in crowd.walkers:
        name='north_patrols' if row['resident'].xy[1]>=100 else 'patrol_'+row['resident'].name
        regional.setdefault(name,[]).append('npc_'+row['resident'].name+'_')
        row['activity_zone']=name
    if crowd.extra is not None:
        for name in crowd.extra.groups:
            regional.setdefault(name,[]).extend('npc_'+row['resident'].name+'_' for row in crowd.extra.rows if row['activity_zone']==name)
    for name,prefixes in regional.items():a.add(name,prefixes)
    if crowd.extra is not None:crowd.extra.activity=a
    # OmniXtreme remains active until its own pause/resume qualification.
    for actor,zone,owner in bindings:a.bind(actor,zone,owner)
    if crowd.moves is not None:crowd.moves.activity=a
    return a


def safe_attach_activity(crowd):
    try:return attach_activity(crowd),None
    except (ValueError,RuntimeError) as error:
        # Unsupported model/version must not disable the existing simulation.
        message=str(error)
        print('Zone activity unavailable; all actors remain active: '+message,flush=True)
        return None,message
