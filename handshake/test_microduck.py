"""CPU policy mapping and lifecycle tests in a shared world."""
import mujoco
import numpy as np
import pytest
from .microduck_npc import attach,MicroduckCrowd,DEFAULT,verify,MODEL
from .prepare_microduck import ROOT


@pytest.fixture
def world():
    if not (ROOT/MODEL).exists():pytest.skip('Run python -m handshake.prepare_microduck')
    s=mujoco.MjSpec.from_string('''<mujoco><option timestep=".004"/><worldbody>
      <geom type="plane" size="0 0 .1"/>
      <body name="hero" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
    </worldbody></mujoco>''')
    attach(s);m=s.compile();d=mujoco.MjData(m);crowd=MicroduckCrowd(m,d)
    return m,d,crowd


def test_prepare_and_apply_never_move_bodies_or_reset_time(world):
    m,d,crowd=world;d.time=17.3;d.qvel[:6]=.1
    mujoco.mj_forward(m,d);q=d.qpos.copy();v=d.qvel.copy();ctrl=d.ctrl.copy()
    crowd.prepare(d.time)
    np.testing.assert_array_equal(d.qpos,q);np.testing.assert_array_equal(d.qvel,v)
    np.testing.assert_array_equal(d.ctrl,ctrl);assert d.time==17.3
    crowd.apply()
    np.testing.assert_array_equal(d.qpos,q);np.testing.assert_array_equal(d.qvel,v);assert d.time==17.3
    assert all(c.net.get_providers()==['CPUExecutionProvider'] for c in crowd.rows)
    assert all(np.isfinite(c.last).all() for c in crowd.rows)


def test_npc_reset_preserves_hero_and_maps_obs_by_names(world):
    m,d,crowd=world;d.qpos[:3]=[1,2,3];d.qvel[:6]=.42;d.time=9
    crowd.reset()
    np.testing.assert_array_equal(d.qpos[:3],[1,2,3]);np.testing.assert_array_equal(d.qvel[:6],.42)
    assert d.time==9
    for c in crowd.rows:
        np.testing.assert_allclose(d.qpos[c.q],DEFAULT)
        obs=c.observation(np.arange(13))
        assert obs.shape==(61,)
        np.testing.assert_allclose(obs[6:20],0,atol=1e-8)
        np.testing.assert_array_equal(obs[-13:],np.arange(13))


def test_no_hidden_recovery_after_failure(world):
    m,d,crowd=world;c=crowd.rows[0];c.failed=True;before=d.qpos.copy();last=c.last.copy()
    c.prepare(30);c.apply()
    np.testing.assert_array_equal(d.qpos,before);np.testing.assert_array_equal(c.last,last)
