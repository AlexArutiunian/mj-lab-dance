import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .husky_controller import model,Husky
from .prepare_husky import ROOT


@pytest.fixture
def scene():
    if not (ROOT/'ckpts/test.onnx').exists():pytest.skip('Run python -m handshake.prepare_husky')
    m=model();d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d)
    return m,d


def test_commands_only_change_actuator_targets_and_never_world_state(scene):
    m,d=scene;c=Husky(m,d);before={n:getattr(d,n).copy() for n in ('qpos','qvel','ctrl','xfrc_applied','qfrc_applied')};time=d.time
    c.prepare(.8,.3,frame_yaw=.2)
    for n,v in before.items():np.testing.assert_array_equal(getattr(d,n),v)
    c.apply()
    for n in ('qpos','qvel','xfrc_applied','qfrc_applied'):np.testing.assert_array_equal(getattr(d,n),before[n])
    assert d.time==time
    assert np.max(abs(m.actuator_gainprm[c.wheels,0]))==0
    assert len(c.last_observation)==395
    for command in [(2,0,0),(.8,2,0),(.8,0,np.nan)]:
        with pytest.raises(ValueError):c.prepare(*command)


def test_reference_frame_is_rotation_covariant_including_history(scene):
    m,d=scene;other=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,other,0)
    a=Husky(m,d);b=Husky(m,other);offset=.7
    for i in range(8):
        angle=i*.02
        for data,rotation in [(d,angle),(other,angle+offset)]:
            rot=Rotation.from_euler('z',rotation);quat=rot.as_quat()[[3,0,1,2]]
            data.qpos[3:7]=quat;data.qpos[b.bq+3:b.bq+7]=quat
            data.qvel[3:6]=[0,0,.2];mujoco.mj_forward(m,data)
        a.prepare(.8,.3,frame_yaw=angle)
        b.prepare(.8,.3,frame_yaw=angle+offset)
        np.testing.assert_allclose(a.last_observation,b.last_observation,atol=2e-6)
        np.testing.assert_allclose(a.last,b.last,atol=1e-5)
