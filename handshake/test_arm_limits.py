import json
import mujoco
import numpy as np
import pytest
import mink
from .robot_contract import physical_arm_limits,ARM_NAMES
from .retarget_core import Retargeter


def test_frozen_sorter_arm_above_legacy_gmr_bound_is_feasible(tmp_path):
    calibration=tmp_path/'calibration.json'
    calibration.write_text(json.dumps({'rotation':np.eye(3).tolist()}))
    engine=Retargeter(calibration,body_only=True)
    model=engine.gmr.model;config=engine.gmr.configuration
    joint=model.joint('left_shoulder_pitch_joint')
    q=config.q.copy();q[joint.qposadr[0]]=1.1563;config.update(q)
    engine.gmr.posture_task.set_target_from_configuration(config)
    lock=mink.VelocityLimit(model,{name:0. for name in ARM_NAMES})
    # Reproduce the previous conflict: the only allowed arm velocity is zero,
    # while a narrower configuration limit demands a negative arm velocity.
    actual=joint.range.copy();joint.range[:]=[-3.0892,1.149]
    with pytest.raises(mink.NoSolutionFound):
        mink.solve_ik(config,[engine.gmr.posture_task],model.opt.timestep,'daqp',
                      limits=[mink.ConfigurationLimit(model),lock],safety_break=False)
    joint.range[:]=actual
    velocity=mink.solve_ik(config,[engine.gmr.posture_task],model.opt.timestep,'daqp',
                           limits=[mink.ConfigurationLimit(model),lock],safety_break=False)
    assert np.isfinite(velocity).all()
    assert abs(velocity[joint.dofadr[0]])<1e-8
    for name,limits in physical_arm_limits().items():
        np.testing.assert_allclose(model.joint(name).range,limits)
