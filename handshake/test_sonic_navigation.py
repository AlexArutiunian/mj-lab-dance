import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .sonic_navigation import Plan,Navigation,PoseTransition
from .physical_live import ReferenceBuffer


def pose():
    q=np.zeros(36);q[2]=.78;q[3]=1;return q


class FakePlanner:
    last_ms=0
    def generate(self,context,*args):return np.tile(context[-1],(44,1))


def test_plan_quaternions_and_joint_velocity_are_time_consistent():
    q=np.tile(pose(),(5,1));q[:,7]=np.arange(5)*.1;q[2,3]=-1
    plan=Plan(3,q);a,v=plan.at(3.05)
    assert a[7]==pytest.approx(.15) and v[0]==pytest.approx(3)
    assert abs(a[3])==pytest.approx(1)
    np.testing.assert_allclose(plan.at(4)[1],0)


def test_stale_controller_input_ramps_to_stop():
    n=Navigation(FakePlanner(),asynchronous=False);n.mode=1;n.enter(pose(),0)
    n.set_command([4,4,4],0)
    assert np.linalg.norm(n.command[:2])==pytest.approx(.8)
    assert n.command[2]==pytest.approx(1)
    for t in np.arange(0,3,.02):n.tick(pose(),float(t),float(t),.02)
    np.testing.assert_allclose(n.velocity,0,atol=1e-10)
    assert not n.set_command([np.nan,0,0],3)


def test_pose_transition_preserves_world_location_heading_and_joint_derivative():
    b=ReferenceBuffer();source=pose();source[7]=.4
    b.add(10,source);b.add(12,source)
    current=pose();current[:2]=[5,3]
    current[3:7]=Rotation.from_euler('z',1).as_quat()[[3,0,1,2]]
    transition=PoseTransition(b,current,10)
    np.testing.assert_allclose(transition.at(10)[0],current)
    final,_=transition.at(11.2)
    np.testing.assert_allclose(final[:2],current[:2])
    np.testing.assert_allclose(final[3:7],current[3:7],atol=1e-10)
    assert final[7]==pytest.approx(.4)
    eps=1e-5
    numerical=(transition.at(10.5+eps)[0][7]-transition.at(10.5-eps)[0][7])/(2*eps)
    assert transition.at(10.5)[1][0]==pytest.approx(numerical,abs=1e-8)


def test_live_upper_reference_preserves_planned_legs_and_holds_last_valid_pose():
    from .sonic_navigation import NavigationUpperBody
    planner=Navigation(FakePlanner(),asynchronous=False);planner.enter(pose(),0)
    wrapped=NavigationUpperBody(planner,pose())
    target=pose();target[19:]=1
    assert wrapped.update(target,.02)
    actual,velocity=wrapped.at(.1);planned,planned_velocity=planner.at(.1)
    np.testing.assert_array_equal(actual[:19],planned[:19])
    np.testing.assert_array_equal(velocity[:12],planned_velocity[:12])
    assert np.max(abs(actual[19:]))<=.03+1e-10
    np.testing.assert_array_equal(wrapped.at(1.)[0][19:],actual[19:])
    invalid=target.copy();invalid[20]=np.nan
    assert not wrapped.update(invalid,.02)
    np.testing.assert_array_equal(wrapped.at(2.)[0][19:],actual[19:])


def test_vector_sampling_matches_scalar_across_pending_boundary_and_clamping():
    from .sonic_navigation import Plan,Navigation
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(11);poses=rng.normal(size=(20,36));poses[:,3:7]=Rotation.random(20,random_state=rng).as_quat()[:,[3,0,1,2]]
    a=Plan(1.,poses);b=Plan(1.25,poses[::-1]);times=np.linspace(.8,2.,101)
    q,v=a.at_many(times)
    for i,t in enumerate(times):
        sq,sv=a.at(t);np.testing.assert_allclose(q[i],sq,atol=1e-12);np.testing.assert_allclose(v[i],sv,atol=1e-12)
    n=Navigation.__new__(Navigation);n.hold=poses[0];n.active=a;n.pending=b
    q,v=n.at_many(times)
    for i,t in enumerate(times):
        sq,sv=n.at(t);np.testing.assert_allclose(q[i],sq,atol=1e-12);np.testing.assert_allclose(v[i],sv,atol=1e-12)


def test_run_speed_presets_and_hard_limit():
    n=Navigation(planner=FakePlanner(),asynchronous=False);n.enter(pose(),0);n.mode=2
    for speed in [1.6,2.4,2.8]:
        assert n.set_run_speed(speed);n.set_command([10,0,0],0);assert n.command[0]==pytest.approx(speed)
    assert not n.set_run_speed(3.2) and not n.set_run_speed(float('nan'))
    n.set_command([2.8,0,0],0);assert n.set_run_speed(1.6);assert np.linalg.norm(n.command[:2])<=1.6
    n.close()


def test_running_command_brakes_within_three_seconds_after_release():
    n=Navigation(planner=FakePlanner(),asynchronous=False);n.enter(pose(),0);n.mode=2;n.velocity[0]=2.8
    for i in range(150):
        t=i*.02;n.set_command([0,0,0],t);n.tick(pose(),t,t,.02)
    assert abs(n.velocity[0])<1e-6
    n.close()


def test_planner_gait_ranges_do_not_request_run_below_training_speed():
    from .sonic_navigation import locomotion_mode
    assert locomotion_mode(0.,True)==0
    assert locomotion_mode(.7,True)==1
    assert locomotion_mode(.8,True)==2
    for speed in [.9,1.2,1.8,2.4,2.4999]:assert locomotion_mode(speed,True)==2
    assert locomotion_mode(2.5,True)==3
    assert locomotion_mode(2.8,True)==3
    assert locomotion_mode(2.4,False)==2
