"""Controller rearming is distinct from an explicitly requested world reset."""
import mujoco
import numpy as np
import pytest
from .sonic_tracker import SonicTracker,ISAAC_TO_MJ


@pytest.mark.parametrize("infer",[False,True])
def test_rearming_preserves_physical_world_and_last_command(tmp_path,infer):
    source=tmp_path/'scene.xml'
    source.write_text('''<mujoco><worldbody>
      <body name="cup" pos="2 0 1"><freejoint/>
        <geom type="sphere" size=".05" mass=".1"/></body>
    </worldbody></mujoco>''')
    source.with_name('scene_metadata.json').write_text('{"objects":{"cup":{"category":"Cup"}}}')
    tracker=SonicTracker(scene=source,device='cpu',physics_dt=.004)
    data=tracker.data
    data.qpos[:2]=[4,5]
    data.qvel[:]=np.linspace(.01,.1,tracker.model.nv)
    data.ctrl[:]=.12
    data.qfrc_applied[:]=.03
    data.xfrc_applied[:]=.02
    data.time=12.34
    tracker.last_action[:]=.17
    tracker.fallen=True;tracker.low_time=.7;tracker.frames=37
    tracker.ready=False
    mujoco.mj_forward(tracker.model,data)
    names=('qpos','qvel','ctrl','qfrc_applied','xfrc_applied','mocap_pos','mocap_quat')
    before={name:getattr(data,name).copy() for name in names}
    origin=tracker.origin.copy();fingers=tracker.finger_target.copy()
    class UnusedReference:
        def at(self,t):
            q=np.r_[[90,80,.78,1,0,0,0],tracker.default]
            return q,np.zeros(29)
    actual=tracker.compute_control(UnusedReference(),0,infer=infer)
    for name in names:np.testing.assert_array_equal(getattr(data,name),before[name],err_msg=name)
    assert data.time==12.34 and tracker.frames==37
    assert tracker.fallen and tracker.low_time==.7 and tracker.ready
    np.testing.assert_array_equal(tracker.origin,origin)
    np.testing.assert_array_equal(tracker.finger_target,fingers)
    np.testing.assert_allclose(actual,tracker.default+tracker.last_action[np.argsort(ISAAC_TO_MJ)]*tracker.scale)
    assert np.isfinite(actual).all()
    if not infer:np.testing.assert_array_equal(tracker.last_action,np.full(29,.17))
    assert len(tracker.history)==10
    for row in tracker.history:
        np.testing.assert_array_equal(row[0],before['qvel'][3:6])
