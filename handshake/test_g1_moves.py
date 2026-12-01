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
    yield m,d,crowd
    crowd.close()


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


def test_catalogue_and_explicit_selection_preserve_other_state(world):
    import time
    from .g1_moves_npc import CLIPS
    from collections import Counter
    assert Counter(c for c,n in CLIPS.values())=={'dance':28,'karate':27,'bonus':5}
    m,d,crowd=world
    with pytest.raises(ValueError):crowd.request('moves_dancer_a','M_Move1',True)
    with pytest.raises(ValueError):crowd.request('moves_dancer_a','J_Dance2_Salsa',False)
    before=d.qpos.copy();vel=d.qvel.copy();t=d.time
    crowd.request('moves_dancer_a','J_Dance2_Salsa',True)
    np.testing.assert_array_equal(d.qpos,before)
    for _ in range(500):
        crowd.poll_request()
        if crowd.menu_status()['state']!='loading':break
        time.sleep(.002)
    assert crowd.menu_status()['state']=='started'
    c=next(c for c in crowd.rows if c.name=='moves_dancer_a')
    assert c.clip=='J_Dance2_Salsa' and d.time==t
    own=np.r_[np.arange(c.root_q,c.root_q+7),c.qa];mask=np.ones(m.nq,bool);mask[own]=False
    np.testing.assert_array_equal(d.qpos[mask],before[mask])
    maskv=np.ones(m.nv,bool);maskv[c.root_v:c.root_v+6]=False;maskv[c.va]=False
    np.testing.assert_array_equal(d.qvel[maskv],vel[maskv])


def test_gallery_http_requires_explicit_reset(world):
    import json,urllib.request,urllib.error
    from .skills_server import SkillsServer
    m,d,crowd=world;s=SkillsServer(crowd,port=0);s.start()
    base='http://127.0.0.1:'+str(s.server.server_port)
    try:
        with urllib.request.urlopen(base+'/catalog') as r:assert len(json.load(r)['clips'])==60
        request=urllib.request.Request(base+'/perform',data=json.dumps(dict(npc='moves_dancer_a',clip='J_Dance2_Salsa')).encode())
        with pytest.raises(urllib.error.HTTPError):urllib.request.urlopen(request)
        assert crowd.menu_status()['state']=='idle'
    finally:s.close()


def test_reference_cache_matches_original_transform_and_invalidates():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from .g1_moves_npc import Controller
    rng=np.random.default_rng(42);c=Controller.__new__(Controller)
    c.p=SimpleNamespace(pos=rng.normal(size=(3,5,3)),quat=Rotation.random(15,random_state=rng).as_quat().reshape(3,5,4)[:,:,[3,0,1,2]])
    c.rotation=Rotation.from_euler('z',.7);c.offset=np.array([5,-2,0]);c.reference_frame=None;c.reference_value=None
    previous=None
    for frame in [0,0,1,2,0]:
        expected=(c.rotation.apply(c.p.pos[frame])+c.offset,
                  (c.rotation*Rotation.from_quat(c.p.quat[frame][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]])
        a,b=c.reference(frame)
        np.testing.assert_array_equal(a,expected[0]);np.testing.assert_array_equal(b,expected[1])
        if previous==frame:assert c.reference(frame)[0] is a
        previous=frame
