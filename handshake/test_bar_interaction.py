import mujoco
import numpy as np
import pytest
from .bar_interaction import BarPour,draw_bar


def scene():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
    <body name="bar_bottle"><freejoint name="bottle"/><geom type="sphere" size=".02" mass=".3"/><site name="bar_bottle_mouth" pos="0 0 .165"/></body>
    <body name="bar_glass"><freejoint name="glass"/><geom type="sphere" size=".04" mass=".1"/><site name="bar_glass_rim" pos="0 0 .13"/></body>
    </worldbody></mujoco>''');return model,mujoco.MjData(model)


def test_pour_requires_tilt_alignment_and_time_and_conserves_volume():
    m,d=scene();p=BarPour(m);mujoco.mj_forward(m,d);p.update(d)
    d.time=.1;p.update(d);assert p.filled_ml==0
    # Invert a bottle with its mouth 10cm above the open cup.
    d.qpos[:7]=[0,0,.395,0,1,0,0];mujoco.mj_forward(m,d)
    for i in range(1,31):d.time=.1+i*.1;p.update(d)
    assert p.filled_ml==pytest.approx(180)
    assert p.spilled_ml>0
    assert p.remaining_ml+p.filled_ml+p.spilled_ml==pytest.approx(500)
    before=p.state();p.update(d);assert p.filled_ml==before['filled_ml']
    d.qpos[0]=1;mujoco.mj_forward(m,d);d.time+=.1;p.update(d)
    assert p.filled_ml==180 and p.spilled_ml>before['spilled_ml']
    scene_=mujoco.MjvScene(m,maxgeom=10);draw_bar(scene_,m,d,p.state());assert scene_.ngeom==1
    p.reset();assert p.remaining_ml==500 and p.filled_ml==p.spilled_ml==0


def test_bottle_below_rim_does_not_fill():
    m,d=scene();d.qpos[:7]=[0,0,.1,0,1,0,0];mujoco.mj_forward(m,d)
    p=BarPour(m);p.update(d);d.time=.1;p.update(d)
    assert p.filled_ml==0 and p.spilled_ml>0
