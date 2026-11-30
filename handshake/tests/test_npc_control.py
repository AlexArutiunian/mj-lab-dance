"""PD vectorization must preserve independent robots, gear and fall damping."""
from types import SimpleNamespace
import numpy as np
import pytest
from handshake.npc_policies import CpuPolicy,CpuPolicyGroup


def controller(data,qa,va,aids,gear):
    c=CpuPolicy.__new__(CpuPolicy)
    c.data=data;c.qa=np.array(qa);c.va=np.array(va);c.aids=np.array(aids)
    c.gear=np.array(gear,dtype=float);c.kp=np.array([20.,40.]);c.kd=np.array([.5,1.])
    c.effort=np.array([2.,3.]);c.target=np.array([.4,-.5]);c.velocity_target=np.array([2.,-1.]);c.last=np.zeros(2)
    return c


def test_group_pd_matches_scalar_with_noncontiguous_joints_and_gears():
    data=SimpleNamespace(qpos=np.array([.1,.2,.3,.4,.5]),qvel=np.array([-.2,.3,-.4,.5,-.6]),ctrl=np.zeros(6))
    a=controller(data,[3,0],[2,4],[4,1],[2,-3]);b=controller(data,[1,4],[0,3],[0,5],[4,1])
    a.apply();b.apply();expected=data.ctrl.copy();data.ctrl[:]=0
    group=CpuPolicyGroup([a,b]);group.apply()
    np.testing.assert_array_equal(data.ctrl,expected)
    group.sync([True,False]);group.apply()
    np.testing.assert_array_equal(data.ctrl[b.aids],np.clip(-b.kd*data.qvel[b.va],-b.effort,b.effort)/b.gear)
    np.testing.assert_array_equal(data.ctrl[a.aids],expected[a.aids])


def test_group_rejects_duplicate_actuators_and_other_scene_data():
    data=SimpleNamespace(qpos=np.zeros(5),qvel=np.zeros(5),ctrl=np.zeros(6))
    a=controller(data,[3,0],[2,4],[4,1],[2,-3]);b=controller(data,[1,4],[0,3],[0,4],[4,1])
    with pytest.raises(ValueError,match='Overlapping'):CpuPolicyGroup([a,b])
    b.data=SimpleNamespace()
    with pytest.raises(ValueError,match='shared data'):CpuPolicyGroup([a,b])
