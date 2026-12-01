import mujoco,numpy as np
from .husky_npc import attach,HuskyCrowd

def test_shared_adapter_maps_own_state_and_keeps_wheels_passive():
 s=mujoco.MjSpec.from_string('<mujoco><option timestep=".004"/><worldbody><geom type="plane" size="0 0 .1"/><body name="hero" pos="0 0 1"><freejoint/><geom type="sphere" mass="1" size=".1"/></body></worldbody></mujoco>');attach(s);m=s.compile();d=mujoco.MjData(m);h=HuskyCrowd(m,d)
 d.qpos[:3]=[1,2,3];d.qvel[:6]=.12;d.time=4
 h.reset()
 np.testing.assert_array_equal(d.qpos[:3],[1,2,3]);np.testing.assert_array_equal(d.qvel[:6],.12);assert d.time==4
 q=d.qpos.copy();v=d.qvel.copy();force=d.qfrc_applied.copy();external=d.xfrc_applied.copy()
 h.prepare(d.time);h.apply()
 np.testing.assert_array_equal(d.qpos,q);np.testing.assert_array_equal(d.qvel,v)
 np.testing.assert_array_equal(d.qfrc_applied,force);np.testing.assert_array_equal(d.xfrc_applied,external)
 assert np.max(abs(m.actuator_gainprm[h.c.wheels,0]))==0
 # Only two articulated roots, with no rider-board weld. Source equalities are steering joints.
 assert all(t!=mujoco.mjtEq.mjEQ_WELD for t in m.eq_type)
