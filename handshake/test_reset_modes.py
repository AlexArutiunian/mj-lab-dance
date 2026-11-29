import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .sonic_tracker import SonicTracker
from .physical_live import reset_scene_state


def test_robot_reset_preserves_world_objects_xy_heading_and_time():
    tracker=SonicTracker(inspire=True,scene='/home/al/.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',second_house=True)
    model,data=tracker.model,tracker.data
    root=model.body('pelvis').id
    qmask=np.zeros(model.nq,bool)
    for j in range(model.njnt):
        if model.body_rootid[model.jnt_bodyid[j]]==root:
            count=7 if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE else 4 if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_BALL else 1
            qmask[model.jnt_qposadr[j]:model.jnt_qposadr[j]+count]=True
    vmask=model.body_rootid[model.dof_bodyid]==root
    parcel=model.joint('carry_parcel_free');a=parcel.qposadr[0];v=parcel.dofadr[0]
    data.qpos[a:a+3]=[9,-2,1.4];data.qvel[v:v+3]=[.1,.2,.3]
    data.qpos[:2]=[7,-4]
    data.qpos[3:7]=Rotation.from_euler('xyz',[.8,.2,.7]).as_quat()[[3,0,1,2]]
    data.time=12.34;tracker.fallen=True
    before_q=data.qpos.copy();before_v=data.qvel.copy()
    reset_scene_state(tracker,None,False,0)
    np.testing.assert_array_equal(data.qpos[~qmask],before_q[~qmask])
    np.testing.assert_array_equal(data.qvel[~vmask],before_v[~vmask])
    np.testing.assert_array_equal(data.qpos[:2],[7,-4])
    assert data.time==12.34 and not tracker.fallen
    np.testing.assert_allclose(data.qpos[tracker.body_q],tracker.default)
    np.testing.assert_allclose(Rotation.from_quat(data.qpos[[4,5,6,3]]).as_euler('xyz'),[0,0,.7],atol=1e-10)
    reset_scene_state(tracker,None,True,0)
    np.testing.assert_array_equal(data.qpos[~qmask],model.qpos0[~qmask])
    np.testing.assert_array_equal(data.qpos[:2],0)
    np.testing.assert_array_equal(data.qvel,0)
    assert data.time==0 and not tracker.fallen
