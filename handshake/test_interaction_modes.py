import socket
import struct
import threading
import time
from types import SimpleNamespace
import numpy as np
from .interaction_modes import HeadHeadingSteering
from .sonic_navigation import Navigation,NavigationUpperBody
from .physical_live import control_loop


def test_head_target_stops_turning_when_robot_matches_and_ignores_idle_or_stale():
    steering=HeadHeadingSteering();manual=np.array([.3,0,0.])
    steering.update(0,True,0)
    np.testing.assert_allclose(steering.command(manual,.5,0,True),manual)
    steering.update(np.deg2rad(30),True,.1)
    turn=steering.command(manual,.5,.1,True)[2]
    assert 0<turn<=.6
    assert steering.command(manual,.5+np.deg2rad(30),.1,True)[2]==0
    np.testing.assert_allclose(steering.command(manual,.5,.5,True),manual)
    steering.update(1,True,.6)
    np.testing.assert_allclose(steering.command([0,0,0],.5,.6,True),0)
    assert steering.command(manual,.5,.6,True)[2]>0
    steering.update(2,True,.7)
    assert steering.command([.3,0,.4],.5,.7,True)[2]==.4
    np.testing.assert_allclose(steering.command(manual,.5,.7,False),manual)


def test_carry_switch_is_continuous_and_returns_exact_planner_reference():
    class Source:
        def at(self,t):
            q=np.zeros(36);q[3]=1;q[19:]=.3+t*.1
            return q,np.full(29,.1)
    source=Source();current=source.at(0)[0];current[19:]=1
    mix=NavigationUpperBody(source,current);mix.set_enabled(True,0,initial=True)
    np.testing.assert_array_equal(mix.at(0)[0],source.at(0)[0])
    assert 0<mix.weight(.4)[0]<1
    before=mix.at(.5)[0];mix.set_enabled(False,.5)
    np.testing.assert_allclose(mix.at(.5)[0],before)
    q,v=mix.at(1.4);expected,ev=source.at(1.4)
    np.testing.assert_array_equal(q,expected);np.testing.assert_array_equal(v,ev)


def test_pause_freezes_actual_mujoco_state_and_ignores_motion_and_reset(tmp_path):
    from .sonic_tracker import SonicTracker
    class Planner:
        last_ms=0.
        def generate(self,context,*args):return np.tile(context[-1],(44,1))
    tracker=SonicTracker(inspire=True)
    q=np.r_[[0,0,.78,1,0,0,0],tracker.default];tracker.reset(q)
    navigation=Navigation(Planner(),asynchronous=False);navigation.mode=1
    navigation.enter(q,time.monotonic())
    args=SimpleNamespace(delay=.25,backend='sonic',navigation_upper_body=False,status_file=str(tmp_path/'status.json'))
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('127.0.0.1',0));sock.setblocking(False)
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    snapshot={};lock=threading.Lock();stop=threading.Event()
    worker=threading.Thread(target=control_loop,args=(tracker,args,sock,snapshot,lock,stop,navigation),daemon=True)
    worker.start()
    def wait_for(predicate):
        end=time.monotonic()+4
        while time.monotonic()<end:
            if predicate():return
            time.sleep(.005)
        raise AssertionError(str(snapshot))
    def send(data):sender.sendto(data,sock.getsockname())
    try:
        wait_for(lambda:tracker.frames>3)
        send(struct.pack('<4sI',b'G1PA',1))
        wait_for(lambda:snapshot.get('state')=='PAUSED BY USER')
        state=[tracker.data.qpos.copy(),tracker.data.qvel.copy(),tracker.data.ctrl.copy()]
        tick=tracker.data.time;frames=tracker.frames
        send(struct.pack('<4sfff',b'G1NV',.7,.2,.5))
        send(struct.pack('<4sI',b'G1NM',0));send(b'G1RS')
        time.sleep(.15)
        for actual,expected in zip([tracker.data.qpos,tracker.data.qvel,tracker.data.ctrl],state):
            np.testing.assert_array_equal(actual,expected)
        assert tracker.data.time==tick and tracker.frames==frames and navigation.mode==0
        # Mode changes are accepted while paused; resume locomotion explicitly.
        send(struct.pack('<4sI',b'G1NM',1))
        wait_for(lambda:navigation.mode==1)
        send(struct.pack('<4sI',b'G1PA',0))
        wait_for(lambda:tracker.frames>frames+3)
        np.testing.assert_array_equal(navigation.command,0)
        assert np.isfinite(tracker.data.qpos).all() and not tracker.fallen
        assert not tracker.data.warning.number.any()
    finally:
        stop.set();worker.join(timeout=4);sender.close();sock.close();navigation.close()
        assert not worker.is_alive()


def test_head_view_does_not_double_robot_turn_and_pitch_tracks():
    steering=HeadHeadingSteering();moving=np.array([.3,0,0.])
    steering.update(.2,True,0,pitch=.1)
    assert steering.view(.5,0,True)==(.5,0.)
    steering.update(.6,True,.1,pitch=.3)
    look=steering.view(.5,.1,True)
    np.testing.assert_allclose(look,[.9,.2])
    assert steering.command(moving,.5,.1,True)[2]>0
    # Body catches up to the look heading. Camera stays at .9, not 1.3.
    np.testing.assert_allclose(steering.view(.9,.2,True),[.9,.2])
    assert steering.command(moving,.9,.2,True)[2]==0
    steering.recenter(.9)
    np.testing.assert_allclose(steering.view(.9,.2,True),[.9,0])


def test_pose_tracking_does_not_add_human_body_rotation_twice():
    steering=HeadHeadingSteering();steering.update(0,False,0)
    steering.view(0,0,False,follow_body=False)
    steering.update(.4,False,.1)
    look=steering.view(.4,.1,False,follow_body=False)
    np.testing.assert_allclose(look,[.4,0])


def test_head_reconnect_reanchors_neutral_heading():
    steering=HeadHeadingSteering();steering.update(2.,False,0,pitch=.2)
    np.testing.assert_allclose(steering.view(.5,0,False),[.5,0])
    steering.update(-2.,False,3,pitch=-.2)
    np.testing.assert_allclose(steering.view(1.,3,False),[1.,0])
