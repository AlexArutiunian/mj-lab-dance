import mujoco
import numpy as np
import pytest
from .g1_moves_npc import attach,MovesCrowd
from .prepare_g1_moves import ROOT


@pytest.fixture
def world():
    if not (ROOT/'model/xmls/g1.xml').exists():pytest.skip('Run python -m handshake.prepare_g1_moves')
    s=mujoco.MjSpec.from_string('''<mujoco><option timestep=".004"/><worldbody><geom type="plane" size="0 0 .1"/>
      <body name="hero" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/>
      <body name="arm"><joint name="hero_joint"/><geom type="sphere" size=".02" mass=".1"/></body></body>
    </worldbody><actuator><motor name="hero_motor" joint="hero_joint"/></actuator></mujoco>''')
    attach(s);m=s.compile();d=mujoco.MjData(m);crowd=MovesCrowd(m,d)
    return m,d,crowd


def test_prepare_and_apply_preserve_shared_physical_state(world):
    m,d,crowd=world;d.time=7.3;d.ctrl[0]=.45;q=d.qpos.copy();v=d.qvel.copy();before=d.ctrl.copy()
    crowd.prepare(d.time)
    np.testing.assert_array_equal(d.qpos,q);np.testing.assert_array_equal(d.qvel,v);np.testing.assert_array_equal(d.ctrl,before)
    crowd.apply()
    assert d.time==7.3 and d.ctrl[0]==.45
    np.testing.assert_array_equal(d.qpos,q);np.testing.assert_array_equal(d.qvel,v)
    assert all(c.p.net.get_providers()==['CPUExecutionProvider'] for c in crowd.rows)


def test_reset_and_failure_do_not_teleport_other_robots(world):
    m,d,crowd=world;d.qpos[:3]=[1,2,3];d.qvel[:6]=.23;d.time=9
    crowd.reset()
    np.testing.assert_array_equal(d.qpos[:3],[1,2,3]);np.testing.assert_array_equal(d.qvel[:6],.23);assert d.time==9
    c=crowd.rows[0];c.failed=True;before=d.qpos.copy();target=c.target.copy()
    c.prepare(90);c.apply()
    np.testing.assert_array_equal(d.qpos,before);np.testing.assert_array_equal(c.target,target)
    assert c.failed and not c.fallen


def test_physical_dance_profile_filters_only_decorative_dancers(monkeypatch):
    from .crowd_layout import selected_residents
    monkeypatch.setenv('G1_MOVES_NPCS','0');before=selected_residents()
    monkeypatch.setenv('G1_MOVES_NPCS','1');after=selected_residents()
    assert len(before)-len(after)==sum(r.role=='dance' for r in before)
    assert tuple(r for r in before if r.role!='dance')==after
    assert any(r.role=='spar' for r in after)
