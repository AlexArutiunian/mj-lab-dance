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


def test_board_is_visible_in_city_without_altering_contact_geometry():
 from .husky_controller import model as native_model
 source=native_model(.004)
 s=mujoco.MjSpec.from_string('<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .1"/></worldbody></mujoco>');attach(s);m=s.compile()
 count=0
 for i in range(source.ngeom):
  name=source.geom(i).name
  if not name.startswith('skateboard/'):continue
  target=m.geom('npc_husky_'+name).id;count+=1
  assert m.geom_group[target]==1
  assert m.geom_contype[target]==source.geom_contype[i]
  assert m.geom_conaffinity[target]==source.geom_conaffinity[i]
  np.testing.assert_array_equal(m.geom_size[target],source.geom_size[i])
  np.testing.assert_array_equal(m.geom_friction[target],source.geom_friction[i])
  np.testing.assert_array_equal(m.geom_rgba[target],source.geom_rgba[i])
 assert count==8
 for i in range(source.nbody):
  name=source.body(i).name
  if name.startswith('skateboard/'):
   target=m.body('npc_husky_'+name).id
   np.testing.assert_allclose(m.body_mass[target],source.body_mass[i],rtol=1e-12,atol=1e-12)
   np.testing.assert_allclose(m.body_inertia[target],source.body_inertia[i],rtol=1e-12,atol=1e-12)


def test_skating_area_does_not_cover_east_sidewalk_and_stays_on_map():
 from .district_layout import RESERVES,DISTRICTS,WORLD_BOUNDS,NAVIGATION_BOUNDS
 from .husky_npc import CENTER
 z=RESERVES['skate_ice'];x,y=z['center'];hx,hy=z['half']
 np.testing.assert_array_equal(CENTER,[x,y])
 assert x-hx>3.4+1.3+.5
 xmin,ymin,xmax,ymax=DISTRICTS['entertainment']['bounds']
 assert xmin<=x-hx and x+hx<=xmax
 assert ymin<=y-hy and y+hy<=ymax

 # Both the map viewport and route planner must contain the relocated park.
 for xmin,ymin,xmax,ymax in (WORLD_BOUNDS,NAVIGATION_BOUNDS):
  assert xmin<=x-hx and x+hx<=xmax
  assert ymin<=y-hy and y+hy<=ymax
