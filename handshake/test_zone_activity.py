import copy
from types import SimpleNamespace
import mujoco
import numpy as np
import pytest
from .zone_activity import Activity


def scene(wall=False):
    xml='''<mujoco><option timestep=".004"><flag sleep="enable"/></option><worldbody>
    <geom type="plane" size="0 0 .1"/>
    <body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
    <body name="npc_ball" pos="25 0 2"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
    WALL</worldbody></mujoco>'''.replace('WALL','<geom type="box" pos="12 0 5" size=".2 10 5"/>' if wall else '')
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    hero=SimpleNamespace(model=m,data=d);a=Activity(hero,near=3,far=5,hidden_delay=.02);z=a.add('ball',['npc_'])
    return m,d,a,z


def test_25_pause_wake_cycles_preserve_momentum_and_local_clock():
    m,d,a,z=scene();d.qvel[z.v]=[.2,.1,.3,.1,.2,.3];mujoco.mj_forward(m,d)
    for _ in range(25):
        q=d.qpos[z.q].copy();v=d.qvel[z.v].copy();t=a.clock('ball',d.time)
        a.suspend('ball')
        for i in range(25):mujoco.mj_step(m,d)
        assert z.paused and not d.tree_awake[z.trees].any()
        np.testing.assert_array_equal(d.qpos[z.q],q)
        assert a.clock('ball',d.time)==pytest.approx(t)
        a.wake('ball')
        np.testing.assert_array_equal(d.qpos[z.q],q)
        np.testing.assert_array_equal(d.qvel[z.v],v)
        assert a.clock('ball',d.time)==pytest.approx(t)
        mujoco.mj_step(m,d)


def test_resume_matches_unpaused_state_evolution():
    m,d,a,z=scene();d.qvel[z.v]=[.2,.1,-.3,0,0,.2];mujoco.mj_forward(m,d)
    reference=copy.copy(d)
    a.suspend('ball')
    for _ in range(50):mujoco.mj_step(m,d)
    a.wake('ball')
    for _ in range(20):mujoco.mj_step(m,d);mujoco.mj_step(m,reference)
    np.testing.assert_allclose(d.qpos[z.q],reference.qpos[z.q],atol=1e-12,rtol=0)
    np.testing.assert_allclose(d.qvel[z.v],reference.qvel[z.v],atol=1e-12,rtol=0)


def test_clear_line_of_sight_prevents_pause_and_wall_allows_it():
    for wall in [False,True]:
        m,d,a,z=scene(wall)
        for _ in range(100):a.update();mujoco.mj_step(m,d)
        assert z.paused==wall


def test_any_player_wakes_and_external_reset_is_not_overwritten():
    m,d,a,z=scene(True);a.suspend('ball');q=d.qpos[z.q].copy()
    # A second observer, independent of the Quest's position and visibility.
    a.observers=lambda:[(np.array([0,0,1.]),m.body('pelvis').id),(np.array([24,0,1.]),m.body('pelvis').id)]
    a.update();assert not z.paused
    a.suspend('ball');d.qpos[z.q[0]]+=1.;changed=d.qpos[z.q].copy()
    a.update();assert not z.paused
    np.testing.assert_array_equal(d.qpos[z.q],changed)
    a.reset();assert z.offset==0 and not z.paused


def test_gated_policy_and_motor_calls_stop_then_resume_without_time_jump():
    m,d,a,z=scene();seen=[]
    owner=SimpleNamespace(prepare=lambda t:seen.append(t),apply=lambda:seen.append('motor'))
    a.bind('ball','ball',owner);owner.prepare(0);owner.apply()
    a.suspend('ball')
    for _ in range(20):owner.prepare(d.time);owner.apply();mujoco.mj_step(m,d)
    assert seen==[0,'motor']
    a.wake('ball');owner.prepare(d.time);owner.apply()
    assert seen==[0,'motor',pytest.approx(0),'motor']


def test_nearby_dynamic_object_prevents_suspension():
    m,d,a,z=scene();d.qpos[0]=24;mujoco.mj_forward(m,d)
    assert not a.isolated(z)


def test_applied_force_wakes_before_step_with_saved_momentum():
    m,d,a,z=scene();d.qvel[z.v[0]]=.7;mujoco.mj_forward(m,d);a.suspend('ball')
    d.xfrc_applied[z.bodies[0],0]=5.
    a.update()
    assert not z.paused and a.error is None
    assert d.qvel[z.v[0]]==.7
    assert d.xfrc_applied[z.bodies[0],0]==5.


def test_selecting_new_skill_wakes_and_rebinds_paused_controller():
    import time
    from .g1_moves_npc import attach,MovesCrowd
    spec=mujoco.MjSpec.from_string('''<mujoco><option timestep=".004"><flag sleep="enable"/></option><worldbody><geom type="plane" size="0 0 .1"/>
    <body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>''')
    attach(spec);m=spec.compile();d=mujoco.MjData(m);crowd=MovesCrowd(m,d)
    a=Activity(SimpleNamespace(model=m,data=d));z=a.add('dance',['npc_moves_dancer_a_','npc_moves_dancer_b_']);crowd.activity=a
    for c in crowd.rows[:2]:a.bind(c.name,'dance',c)
    try:
        a.suspend('dance');assert z.paused
        other=crowd.rows[1];q=d.qpos[other.qa].copy();v=z.snapshot['v'].copy()
        for _ in range(100):mujoco.mj_step(m,d)
        crowd.request('moves_dancer_a','J_Dance2_Salsa',True)
        for _ in range(1000):
            crowd.poll_request()
            if crowd.menu_status()['state']!='loading':break
            time.sleep(.002)
        assert crowd.menu_status()['state']=='started'
        assert not z.paused and z.snapshot is None
        c=crowd.rows[0];c.prepare(d.time)
        assert c.frame==0 and c.start==pytest.approx(a.clock('dance',d.time))
        np.testing.assert_array_equal(d.qpos[other.qa],q)
        a.reset();assert z.offset==0 and not z.paused
        np.testing.assert_array_equal(m.tree_sleep_policy[z.trees],z.policy)
    finally:crowd.close()


def test_velocity_perturbation_preserves_other_saved_components():
    m,d,a,z=scene();d.qvel[z.v]=[.7,.1,.2,0,0,0];mujoco.mj_forward(m,d);a.suspend('ball')
    d.qvel[z.v[1]]=.5;a.update()
    assert not z.paused and a.error is None
    np.testing.assert_array_equal(d.qvel[z.v],[.7,.5,.2,0,0,0])


def test_reset_restarts_visibility_schedule():
    m,d,a,z=scene(True);a.last_check=100.;a.error='test';a.reset()
    assert a.last_check==-np.inf and a.error is None


def test_actual_third_person_camera_can_keep_hidden_from_body_zone_awake():
    import time
    m,d,a,z=scene(True);a.suspend('ball');assert z.paused
    a.hero.zone_camera_views={'third':(time.monotonic(),np.array([24.,0,1.4]))}
    a.update();assert not z.paused
    a.hero.zone_camera_views={'third':(time.monotonic()-2,np.array([24.,0,1.4]))}
    assert len(a.observers())==1


def test_unsupported_model_keeps_original_controllers_active():
    from unittest.mock import patch
    from .zone_activity import safe_attach_activity
    owner=SimpleNamespace(moves=SimpleNamespace())
    with patch('handshake.zone_activity.attach_activity',side_effect=ValueError('unsupported tendon')):
        activity,issue=safe_attach_activity(owner)
    assert activity is None and issue=='unsupported tendon'
    assert not hasattr(owner.moves,'activity')


def test_real_mjv_camera_mailbox_has_independent_position():
    from .zone_activity import publish_camera
    m,d,a,z=scene();view=mujoco.MjvScene(m,maxgeom=100);camera=mujoco.MjvCamera()
    camera.lookat[:]=[0,0,1];camera.distance=3
    mujoco.mjv_updateScene(m,d,mujoco.MjvOption(),None,camera,mujoco.mjtCatBit.mjCAT_ALL,view)
    publish_camera(a.hero,'third',view)
    expected=np.mean([c.pos.copy() for c in view.camera],axis=0)
    view.camera[0].pos[:]=0
    np.testing.assert_array_equal(a.hero.zone_camera_views['third'][1],expected)
    assert len(a.observers())==1


def test_render_camera_cone_culls_behind_and_wakes_on_turn():
    import time
    m,d,a,z=scene();eye=np.array([0.,0.,1.4])
    a.hero.zone_camera_views={'fpv':(time.monotonic(),eye,np.array([-1.,0,0]))}
    assert len(a.observers())==1
    assert not a.in_view(z,eye)
    a.suspend('ball');a.last_check=d.time
    a.checked_directions={'fpv':np.array([-1.,0,0])}
    a.hero.zone_camera_views={'fpv':(time.monotonic(),eye,np.array([1.,0,0]))}
    assert a.in_view(z,eye)
    a.update();assert not z.paused


def test_secondary_camera_keeps_an_island_visible():
    import time
    m,d,a,z=scene();eye=np.array([0.,0.,1.4])
    a.hero.zone_camera_views={'fpv':(time.monotonic(),eye,np.array([-1.,0,0])),
                            'third':(time.monotonic(),eye+[0,1,0],np.array([1.,0,0]))}
    assert a.visible(z,a.observers())


def test_explicit_distance_lod_and_second_observer_wakeup(monkeypatch):
 monkeypatch.setenv('G1_NPC_SIM_DISTANCE','20')
 m,d,a,z=scene();assert a.simulation_distance==20
 for _ in range(100):a.update();mujoco.mj_step(m,d)
 assert z.paused and z.reason=='distant simulation paused'
 a.observers=lambda:[(np.array([15.,0,1.4]),m.body('pelvis').id)]
 a.last_check=-np.inf;a.update();assert not z.paused


def test_swept_guard_recomputes_after_same_time_velocity_change():
 m,d,a,z=scene();assert a.isolated(z)
 d.qvel[0]=1000.;mujoco.mj_forward(m,d)
 assert not a.isolated(z)
