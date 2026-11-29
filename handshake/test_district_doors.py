"""Integration gates using actual downloaded source meshes; no network in tests."""
import mujoco
import numpy as np
import pytest
from .district_assets import ROOT
from .district_scene import scaled_asset


@pytest.mark.parametrize('slug,joint,open_value,ray_x,ray_z',[
    ('door','leaf_joint',1.6,0,1),
    ('sliding-door','slide_joint',.46,-.22,1),
    ('entrance-turnstile','gate_joint',1.5,.15,.6),
])
def test_closed_gate_blocks_ray_and_open_gate_clears_it(slug,joint,open_value,ray_x,ray_z):
    if not (ROOT/'mjcf'/slug/'model.xml').exists():pytest.skip('Local district assets not installed')
    spec=scaled_asset(slug);m=spec.compile();d=mujoco.MjData(m)
    hit=np.array([-1],np.int32);groups=np.array([0,0,0,1,0,0],np.uint8)
    def cast():
        mujoco.mj_forward(m,d)
        return mujoco.mj_ray(m,d,np.array([ray_x,-1,ray_z]),np.array([0,1,0.]),groups,1,-1,hit)
    assert cast()>0
    d.qpos[m.joint(joint).qposadr[0]]=open_value
    assert cast()<0


@pytest.mark.parametrize('slug,joint,force',[
    ('door','leaf_joint',10),('sliding-door','slide_joint',30),
    ('entrance-turnstile','gate_joint',8),('revolving-door','wings_joint',15),
    ('train-wagon','door_l_joint',80),
])
def test_actual_source_mechanism_moves_under_force(slug,joint,force):
    if not (ROOT/'mjcf'/slug/'model.xml').exists():pytest.skip('Local district assets not installed')
    spec=scaled_asset(slug);spec.option.timestep=.004;m=spec.compile();d=mujoco.MjData(m);j=m.joint(joint)
    d.qfrc_applied[j.dofadr[0]]=force
    for _ in range(250):mujoco.mj_step(m,d)
    assert abs(d.qpos[j.qposadr[0]])>.05
    assert np.isfinite(d.qpos).all()
    assert sum(w.number for w in d.warning)==0



def test_outward_door_opens_by_pulling_the_physical_handle():
    if not (ROOT/'mjcf/door/model.xml').exists():pytest.skip('Local district assets not installed')
    s=scaled_asset('door',scale=(1.4,1,1));s.option.timestep=.002
    # Outward opening, as in the cafe. Probe moves through contact, not a joint force.
    next(j for j in s.joints if j.name=='leaf_joint').range=[-1.8,0]
    probe=s.worldbody.add_body(name='probe');probe.add_freejoint(name='probe_free')
    probe.add_geom(name='probe_sphere',type=mujoco.mjtGeom.mjGEOM_SPHERE,size=[.010,0,0],contype=1,conaffinity=15,mass=.1)
    m=s.compile();d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    handle=m.geom('handle_front_lever').id;j=m.joint('leaf_joint');hinge=d.xanchor[j.id].copy();center=d.geom_xpos[handle].copy()
    start=center+np.array([0,.027,0]);a=m.joint('probe_free').qposadr[0];v=m.joint('probe_free').dofadr[0];bid=m.body('probe').id;d.qpos[a:a+3]=start;mujoco.mj_forward(m,d)
    forces=[];contacts=0
    for i in range(1500):
     angle=-1.1*(.5-.5*np.cos(np.pi*min(1,i/1300)));c,s=np.cos(angle),np.sin(angle);R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
     target=hinge+R@(start-hinge);force=350*(target-d.xpos[bid])-15*d.qvel[v:v+3]+np.array([0,0,.981]);force*=min(1,10/max(np.linalg.norm(force),1e-9));d.xfrc_applied[bid,:3]=force;mujoco.mj_step(m,d)
     for k,contact in enumerate(d.contact):
      if m.geom('probe_sphere').id in contact.geom:
       f=np.zeros(6);mujoco.mj_contactForce(m,d,k,f);forces.append(np.linalg.norm(f[:3]));contacts+=1
    metrics=dict(angle=float(d.qpos[j.qposadr[0]]),contacts=contacts,max_contact_n=max(forces,default=0),handle_height=float(center[2]),warnings=sum(w.number for w in d.warning))
    assert d.qpos[j.qposadr[0]]<-.6 and contacts>0

    assert max(forces)<30
    assert metrics["warnings"]==0
    assert .95<metrics["handle_height"]<1.1
