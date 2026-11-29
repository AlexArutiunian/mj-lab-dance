import numpy as np
import pytest
from .retarget_stability import sole_orientation_blend


def test_level_supported_sole_rejects_small_orientation_noise():
    assert sole_orientation_blend([.01,0,.008],[.01,0,.008,.012,.005,.009])==0


def test_squat_with_heel_raised_keeps_pitch_even_if_other_ankle_is_higher():
    assert sole_orientation_blend([.12,0,.005],[.12,0,.005,.16,.07,.08])==1


def test_airborne_sole_keeps_tilt_and_world_height_origin_does_not_matter():
    foot=np.array([.2,.21,.22]);all_heights=np.r_[foot,[0,.01,.02]]
    assert sole_orientation_blend(foot,all_heights)==1
    for shift in [-10,0,3]:
        assert sole_orientation_blend(foot+shift,all_heights+shift)==pytest.approx(1)
