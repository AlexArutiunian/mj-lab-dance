"""The actual paused UDP handler must submit a new goal, not pre-deduplicate it."""
import json,socket,threading,time
from collections import deque
from types import SimpleNamespace
import mujoco,numpy as np
import pytest
from .physical_live import control_loop
from .sonic_navigation import Navigation
import struct
from .autopilot_protocol import goal_packet

@pytest.mark.parametrize("navigation_mode",[1,2])
def test_new_goal_reaches_planner_through_real_paused_control_loop(tmp_path,navigation_mode):
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="0 0 .1"/><body name="pelvis" pos="0 0 .78"><freejoint/><geom type="box" size=".1 .1 .3" mass="10"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    tracker=SimpleNamespace(model=model,data=data,steps=np.array([0]),dt=.02,frames=0,ready=True,fallen=False,origin=np.zeros(2),timings=deque(),device='cpu')
    navigation=SimpleNamespace(max_run_speed=2.4,mode=navigation_mode,heading=0,planner=SimpleNamespace(last_ms=0),calls=0,set_command=lambda *a:True)
    navigation.command=np.zeros(3)
    navigation.set_run_speed=lambda speed:Navigation.set_run_speed(navigation,speed)
    path=tmp_path/'status.json';args=SimpleNamespace(delay=.25,start_paused=True,navigation_upper_body=False,autopilot=True,district=False,backend='sonic',status_file=path)
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('127.0.0.1',0));sock.setblocking(False)
    client=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);stop=threading.Event();snapshot={}
    worker=threading.Thread(target=control_loop,args=(tracker,args,sock,snapshot,threading.Lock(),stop,navigation),daemon=True)
    worker.start();packet=goal_packet(1,0)
    try:
        client.sendto(packet,sock.getsockname());state={};deadline=time.monotonic()+4
        while time.monotonic()<deadline:
            if 'error' in snapshot:raise AssertionError(snapshot['error'])
            try:state=json.loads(path.read_text())
            except (OSError,ValueError):pass
            if state.get('autopilot',{}).get('state')=='ready':break
            time.sleep(.02)
        assert state['paused'] and state['autopilot']['state']=='ready',state
        assert state['autopilot']['goal']==[1,0] and state['autopilot']['active']
        assert state['autopilot']['path']
        client.sendto(struct.pack('<4sI',b'G1NM',2),sock.getsockname())
        client.sendto(struct.pack('<4sf',b'G1SP',1.6),sock.getsockname())
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            try:state=json.loads(path.read_text())
            except (OSError,ValueError):pass
            if state.get('autopilot',{}).get('speed_mode')==2 and abs(state['autopilot']['max_speed_m_s']-1.6)<1e-5:break
            time.sleep(.02)
        assert state['autopilot']['active'] and state['autopilot']['goal']==[1,0]
        assert state['autopilot']['speed_mode']==2 and state['autopilot']['max_speed_m_s']==pytest.approx(1.6)
        np.testing.assert_allclose(data.qpos[:3],[0,0,.78])
    finally:stop.set();worker.join(5);client.close();sock.close()
