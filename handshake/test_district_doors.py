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
