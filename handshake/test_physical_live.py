import numpy as np
import pytest
from .physical_live import ReferenceBuffer,ReferenceClock


def pose():
    q=np.zeros(36);q[3]=1;return q


def test_live_reference_uses_real_timestamps_and_no_extrapolation():
    b=ReferenceBuffer();a=pose();z=pose();z[7]=1
    assert b.add(10,a) and b.add(10.5,z)
    q,v=b.at(10.25)
    assert q[7]==pytest.approx(.5) and v[0]==pytest.approx(2)
    assert b.at(10)[0][7]==pytest.approx(0)
    assert b.at(10.5)[0][7]==pytest.approx(1)
    with pytest.raises(ValueError):b.at(10.51)
    with pytest.raises(ValueError):b.at(9.99)


def test_quaternion_sign_does_not_create_a_rotation_jump():
    b=ReferenceBuffer();a=pose();z=pose();z[3]=-1
    b.add(0,a);b.add(1,z)
    q,_=b.at(.5)
    assert abs(q[3])==pytest.approx(1)
    assert np.linalg.norm(q[4:7])<1e-8


def test_invalid_and_out_of_order_reference_cannot_poison_buffer():
    b=ReferenceBuffer();assert b.add(1,pose())
    assert not b.add(1,pose()) and not b.add(.5,pose())
    q=pose();q[7]=np.nan;assert not b.add(2,q)
    q=pose();q[3]=0;assert not b.add(2,q)
    assert len(b.samples)==1


def test_clock_extends_delay_without_losing_future_or_stopping_selection():
    clock=ReferenceClock(.25,.02,.18)
    first=clock.choose(10,9,9.85)
    assert 10-first==pytest.approx(.33,abs=2e-6)
    assert first+.18<9.85
    # Another physics tick can run even though a new camera frame is not here.
    second=clock.choose(10.02,9,9.85)
    assert second==first


def test_clock_changes_delay_without_backwards_time_or_large_forward_jump():
    clock=ReferenceClock(.30,.02,.18)
    first=clock.choose(10,9,10)
    assert clock.set_delay(.25)
    second=clock.choose(10.02,9,10.02)
    assert first<=second<=first+.022+1e-9
    assert clock.set_delay(.5)
    assert clock.choose(10.04,9,10.04)>=second


def test_clock_requires_a_complete_real_future_window():
    clock=ReferenceClock(.25,.02,.18)
    assert clock.choose(10,9.9,10) is None
    assert not clock.set_delay(.18)
    assert not clock.set_delay(float('nan'))
    assert not clock.set_delay(2)


def test_clock_does_not_stop_at_every_camera_frame():
    clock=ReferenceClock(.25,.02,.18,reserve_ticks=2);previous=None;holds=0;delays=[]
    for deadline in np.arange(1,21,.02):
        stamps=np.arange(0,deadline,.095)
        arrived=stamps+.15+.02*np.sin(3*stamps)<=deadline
        newest=stamps[arrived][-1]
        selected=clock.choose(float(deadline),0,float(newest))
        assert selected is not None and selected+.18<newest
        if previous is not None:
            assert selected>=previous
            holds+=int(selected-previous<1e-5)
        previous=selected;delays.append(deadline-selected)
    # Includes buffer warm-up. No extrapolation or dropped physics ticks.
    assert holds<10
    assert max(delays)<.5


def test_incomplete_transition_window_waits_without_advancing_tracker():
    from .physical_live import try_reference_step
    from .sonic_navigation import PoseTransition
    from types import SimpleNamespace
    calls=[]
    tracker=SimpleNamespace(steps=np.arange(10),dt=.02,step=lambda source,t:calls.append(t))
    b=ReferenceBuffer();b.add(10,pose());b.add(10.1,pose())
    transition=PoseTransition(b,pose(),10)
    assert not try_reference_step(tracker,transition,10)
    assert not calls
    b.add(10.3,pose())
    assert try_reference_step(tracker,transition,10)
    assert calls==[10]


def test_reference_guard_does_not_hide_tracker_errors():
    from .physical_live import try_reference_step
    from types import SimpleNamespace
    def broken(source,t):raise ValueError('model failure')
    tracker=SimpleNamespace(steps=np.arange(10),dt=.02,step=broken)
    b=ReferenceBuffer();b.add(10,pose());b.add(10.3,pose())
    with pytest.raises(ValueError,match='model failure'):
        try_reference_step(tracker,b,10)


def test_batch_reference_and_transition_match_scalar():
    from .sonic_navigation import PoseTransition
    b=ReferenceBuffer()
    from scipy.spatial.transform import Rotation
    for t in np.linspace(0,1,30):
        q=pose();q[7:]=t;q[3:7]=Rotation.from_euler('z',.8*t).as_quat()[[3,0,1,2]]
        b.add(t,q)
    source=PoseTransition(b,pose(),0)
    times=np.linspace(.05,.95,10)
    qs,vs=source.at_many(times)
    for i,t in enumerate(times):
        q,v=source.at(t)
        np.testing.assert_allclose(qs[i],q,atol=1e-12)
        np.testing.assert_allclose(vs[i],v,atol=1e-12)


def test_reference_cache_refreshes_when_the_bounded_window_changes():
    b=ReferenceBuffer()
    for t in range(200):
        q=pose();q[7]=t;b.add(t,q)
    first=b.at_many([198.5])[0][0]
    q=pose();q[7]=400;b.add(200,q)
    latest=b.at_many([199.5])[0][0]
    assert first[7]==pytest.approx(198.5)
    assert latest[7]==pytest.approx(299.5)
    with pytest.raises(ValueError):b.at(0)
