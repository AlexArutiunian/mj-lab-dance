"""Real asset namespaces/FK/contact masks and independent policy history gates."""
from pathlib import Path
from types import SimpleNamespace
from collections import deque
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import pytest
from .crowd_layout import RESIDENTS,ROUTES
from .crowd_scene import add_residents,robot_root,ROBOT
from .crowd import Crowd,Motion
from .sonic_tracker import SonicTracker


def test_roles_and_routes_are_unambiguous():
    assert len({r.name for r in RESIDENTS})==len(RESIDENTS)==9
    assert len([r for r in RESIDENTS if r.role=='spar'])==2
    for r in RESIDENTS:
        if r.role in ('walk','run'):assert tuple(ROUTES[r.name][0])==r.xy


def test_visual_resident_has_no_contact_and_world_fk_is_not_double_translated():
    if not ROBOT.exists():pytest.skip('SONIC robot assets unavailable')
    resident=next(r for r in RESIDENTS if r.role=='idle')
    spec=mujoco.MjSpec();add_residents(spec,[resident]);m=spec.compile();d=mujoco.MjData(m)
    assert m.nq==0 and m.nmocap==30
    assert np.all(m.geom_contype==0) and np.all(m.geom_conaffinity==0)
    c=Crowd.__new__(Crowd);c.data=d
    c.fk=mujoco.MjModel.from_xml_string(ET.tostring(robot_root(),encoding='unicode'));c.fkd=mujoco.MjData(c.fk)
    c.fk_q=np.arange(7,36);c.hero=SimpleNamespace(default=np.zeros(29))
    bodies=np.arange(1,c.fk.nbody);ids=np.array([m.body_mocapid[m.body('npc_'+resident.name+'_'+c.fk.body(int(b)).name).id] for b in bodies])
    from .visual_kinematics import VisualKinematics
    c.visual_cache={id(None):VisualKinematics(c.fk,c.fk_q,lambda t:np.r_[0,0,.78,1,0,0,0,c.hero.default])}
    c.performers=[(resident,None,ids,bodies)];c.animate(0);mujoco.mj_forward(m,d)
    np.testing.assert_allclose(d.xpos[m.body('npc_'+resident.name+'_pelvis').id],[*resident.xy,.78],atol=1e-8)


def test_skipping_npc_inference_keeps_feedback_at_50hz_and_hero_action_intact():
    c=SonicTracker.__new__(SonicTracker);c.root_q=50;c.root_v=40;c.body_q=np.arange(60,89);c.body_v=np.arange(50,79)
    c.data=SimpleNamespace(qpos=np.zeros(100),qvel=np.zeros(100));c.data.qpos[53]=1
    c.data.qpos[c.body_q]=.2;c.default=np.zeros(29);c.last_action=np.ones(29)*.3;c.scale=np.ones(29)*.4;c.history=deque(maxlen=10);c.ready=True
    c.encoder=SimpleNamespace(run=lambda *_:pytest.fail('Skipped inference called encoder'))
    target=c.compute_control(None,0,infer=False)
    np.testing.assert_allclose(target,.12);assert len(c.history)==1
    np.testing.assert_allclose(c.history[0][1],.2)
    assert c.data.qpos[0]==0 and c.data.qpos[3]==0


def test_motion_loop_is_finite_and_continuous_across_the_join(tmp_path):
    q=np.zeros((10,29));q[-1]=.5;positions=np.zeros((10,1,3));positions[:,:,2]=.8
    quats=np.zeros((10,1,4));quats[:,:,0]=1
    p=tmp_path/'motion.npz';np.savez(p,joint_pos=q,body_pos_w=positions,body_quat_w=quats,fps=50)
    m=Motion(p);end=m.duration+m.blend
    np.testing.assert_allclose(m.at(end-1e-6),m.at(end+1e-6),atol=1e-4)
    assert np.isfinite(m.at(1e6)).all()


def test_map_contains_enterable_gym_and_studio_targets():
    from .map_features import build_features
    from .navigation_targets import targets
    if not (Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3.json').exists():pytest.skip('Scene assets unavailable')
    goals={r['id']:r['goal'] for r in targets(build_features())}
    from .district_layout import venue_approach
    assert goals['gym']==list(venue_approach('gym')) and goals['dance_studio']==list(venue_approach('dance_studio'))
    assert goals['robot_walk']==[0,181] and goals['h2_exhibit']==list(venue_approach('workshop'))


def test_attached_walkers_never_bring_another_floor():
    if not ROBOT.exists():pytest.skip('SONIC robot assets unavailable')
    s=mujoco.MjSpec();s.worldbody.add_geom(name='only_floor',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,.1])
    add_residents(s,[r for r in RESIDENTS if r.role in ('walk','run')]);m=s.compile()
    assert np.count_nonzero(m.geom_type==mujoco.mjtGeom.mjGEOM_PLANE)==1
    assert m.jnt_type.tolist().count(mujoco.mjtJoint.mjJNT_FREE)==3
