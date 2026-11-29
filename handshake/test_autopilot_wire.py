"""The actual paused UDP handler must submit a new goal, not pre-deduplicate it."""
import json,socket,threading,time
from collections import deque
from types import SimpleNamespace
import mujoco,numpy as np
from .physical_live import control_loop
from .autopilot_protocol import goal_packet

def test_new_goal_reaches_planner_through_real_paused_control_loop(tmp_path):
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="0 0 .1"/><body name="pelvis" pos="0 0 .78"><freejoint/><geom type="box" size=".1 .1 .3" mass="10"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    tracker=SimpleNamespace(model=model,data=data,steps=np.array([0]),dt=.02,frames=0,ready=True,fallen=False,origin=np.zeros(2),timings=deque(),device='cpu')
    navigation=SimpleNamespace(mode=1,heading=0,planner=SimpleNamespace(last_ms=0),calls=0,set_command=lambda *a:True)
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
        np.testing.assert_allclose(data.qpos[:3],[0,0,.78])
    finally:stop.set();worker.join(5);client.close();sock.close()
