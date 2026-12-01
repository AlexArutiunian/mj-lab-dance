import json
import socket
import threading
import time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from .navigation_costmap import inflate,plan_path,SceneCostmap
from .autopilot import PathFollower,Autopilot
from .autopilot_protocol import goal_packet,stop_packet,parse


def test_astar_avoids_obstacles_and_cannot_cut_a_diagonal_corner():
    occupied=np.zeros((60,80),np.uint8);occupied[10:50,38:42]=1
    grid=inflate(occupied,[0,0],.1,.18,0)
    path,info=plan_path(grid,[1,3],[7,3]);assert len(path)>2
    assert all(grid.segment_free(a,b) for a,b in zip(path,path[1:]))
    assert info['length_m']>6
    blocked=np.zeros((5,5),np.uint8);blocked[1,2]=1;blocked[2,1]=1
    with pytest.raises(ValueError):plan_path(inflate(blocked,[0,0],1,0,0),[1.5,1.5],[2.5,2.5])


def test_closed_room_has_no_path_without_slow_exhaustive_search():
    walls=np.zeros((50,50),np.uint8);walls[10:40,10]=1;walls[10:40,39]=1;walls[10,10:40]=1;walls[39,10:40]=1
    grid=inflate(walls,[0,0],.1,.1,0)
    with pytest.raises(ValueError,match='Нет пути'):plan_path(grid,[.5,2],[2,2])


def test_protocol_rejects_replay_expired_and_nonfinite_goals():
    ns=time.monotonic_ns();raw=goal_packet(-6.5,4,ns)
    assert parse(raw,ns/1e9,0)==(ns,[-6.5,4])
    assert parse(raw,ns/1e9,ns) is None
    assert parse(raw,ns/1e9+3,0) is None
    assert parse(stop_packet(ns),ns/1e9,0)==(ns,None)
    with pytest.raises(ValueError):goal_packet(float('nan'),0)
    with pytest.raises(ValueError):goal_packet(1e100,0)


def test_pure_pursuit_converges_and_checks_future_collision_arc():
    grid=inflate(np.zeros((160,160),np.uint8),[-8,-8],.1,.38,0)
    follower=PathFollower([[0,0],[0,2],[2,3]])
    xy=np.zeros(2);yaw=0.
    for _ in range(1800):
        cmd,state=follower.command(xy,yaw,grid)
        if state=='arriving':break
        xy+=cmd[0]*np.array([np.cos(yaw),np.sin(yaw)])*.02;yaw+=cmd[2]*.02
    assert np.linalg.norm(xy-[2,3])<.36
    obstacle=np.zeros((160,160),np.uint8);obstacle[79:82,85:87]=1
    blocked=inflate(obstacle,[-8,-8],.1,.2,0)
    assert not PathFollower.arc_free([0,0],0,[.4,0,0],blocked,seconds=2)


def test_real_scene_map_ignores_robot_and_respects_door_state():
    import mujoco
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
    <geom type="plane" size="0 0 .1"/>
    <body name="pelvis" pos="0 0 .7"><freejoint/><geom type="box" size=".2 .2 .5" mass="10"/></body>
    <body pos="2 0 0"><joint name="door" axis="0 0 1"/><geom type="box" pos="0 .5 1" size=".04 .5 1" mass="5"/></body>
    </worldbody></mujoco>''');data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    builder=SceneCostmap(model,data,resolution=.1,radius=.1,bounds=(-2,-2,4,4))
    closed=builder.build(builder.snapshot(data),0)
    assert closed.free([0,0]) and not closed.free([2,.5])
    data.qpos[model.joint('door').qposadr[0]]=np.pi/2;mujoco.mj_forward(model,data)
    opened=builder.build(builder.snapshot(data),1)
    assert opened.free([2,.5])


def test_map_goal_endpoint_transmits_only_after_explicit_post(tmp_path):
    from urllib.request import Request,urlopen
    from .map_server import create_server
    from .map_features import build_features
    if not (Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3.json').exists():pytest.skip('Local scene assets missing')
    state=tmp_path/'state.json';state.write_text(json.dumps(dict(timestamp=time.monotonic(),pose_xy=[0,0],heading_rad=0,paused=True,autopilot=dict(enabled=True))))
    receiver=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);receiver.bind(('127.0.0.1',0));receiver.settimeout(2)
    server=create_server(0,build_features(),state,receiver.getsockname()[1]);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        request=Request(f'http://127.0.0.1:{server.server_port}/goal',data=json.dumps(dict(goal=[-6.5,4])).encode(),headers={'Content-Type':'application/json'})
        result=json.load(urlopen(request));assert result['accepted']
        packet,_=receiver.recvfrom(100);assert parse(packet,time.monotonic(),0)[1]==[-6.5,4]
    finally:server.shutdown();server.server_close();receiver.close();thread.join(timeout=2)


@pytest.mark.parametrize("navigation_mode",[1,2])
def test_browser_confirms_semantic_goal_and_exports_actual_gaze_rectangles(tmp_path,navigation_mode):
    pytest.importorskip('playwright.sync_api')
    from playwright.sync_api import sync_playwright
    from .map_server import create_server,map_target_packet
    from .map_features import build_features
    if not (Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3.json').exists():pytest.skip('Local scene assets missing')
    status=tmp_path/'live.json'
    status.write_text(json.dumps(dict(timestamp=time.monotonic(),pose_xy=[0,0],heading_rad=0,paused=True,navigation_mode=navigation_mode,carry_mode=False,fallen=False,autopilot=dict(enabled=True,active=False,state='idle',message='Готов'))))
    receiver=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);receiver.bind(('127.0.0.1',0));receiver.settimeout(3)
    server=create_server(0,build_features(),status,receiver.getsockname()[1]);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel='chrome',headless=True,args=['--disable-gpu'])
            try:
                page=browser.new_page(viewport=dict(width=900,height=1100));errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(f'http://127.0.0.1:{server.server_port}/');page.wait_for_function('window.mapReady===true && apAvailable')
                page.locator('.district-tabs [data-district="services"]').click()
                assert page.evaluate('selectedGoal===null && pendingRequest===null')
                receiver.settimeout(.05)
                with pytest.raises(socket.timeout):receiver.recvfrom(100)
                receiver.settimeout(3)
                page.locator('[data-target-id="restaurant"]').click()
                page.get_by_role('button',name='Идти сюда',exact=True).click()
                packet,_=receiver.recvfrom(100);assert parse(packet,time.monotonic(),0)[1]==[8.5,91]
                page.goto(f'http://127.0.0.1:{server.server_port}/?panel=1');page.wait_for_function('window.mapReady===true')
                page.evaluate('g1SelectDistrictByIndex(2)')
                rects=page.evaluate('g1MapTargets()')
                assert 4<len(rects)<=16
                assert all(all(0<=v<=1 for v in t['rect']) for t in rects)
                assert next(t for t in rects if t['caption']=='CAFE ENTRY')['goal']==[8.5,91]
                assert len(map_target_packet(rects))==8+52*len(rects)
                assert not errors
            finally:browser.close()
    finally:server.shutdown();server.server_close();receiver.close();thread.join(timeout=2)


def test_moving_obstacle_brakes_and_replans_without_moving_robot_state():
    import mujoco
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
    <body name="pelvis" pos="0 0 .7"><freejoint/><geom type="sphere" size=".1" mass="10"/></body>
    <body name="obstacle" pos="4 0 .6"><freejoint name="obstacle_free"/><geom type="box" size=".15 .15 .5" mass="1"/></body>
    </worldbody></mujoco>''');data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    ap=Autopilot(model,data)
    try:
        ap.request([2,0],data,time.monotonic());end=time.monotonic()+5
        while ap.follower is None and time.monotonic()<end:ap.poll(time.monotonic());time.sleep(.01)
        assert ap.follower is not None
        a=model.joint('obstacle_free').qposadr[0];data.qpos[a:a+3]=[.9,0,.6];mujoco.mj_forward(model,data)
        robot=data.qpos[:7].copy();ap.last_refresh=-np.inf;end=time.monotonic()+5;detected=False
        while time.monotonic()<end:
            command=ap.command(data,0,0,time.monotonic())
            if ap.replans:
                assert command[0]==0;detected=True;break
            time.sleep(.01)
        assert detected
        np.testing.assert_array_equal(data.qpos[:7],robot)
    finally:ap.close()


def test_stuck_robot_stops_instead_of_walking_forever():
    import mujoco
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="pelvis" pos="0 0 .7"><freejoint/><geom type="sphere" size=".1" mass="10"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data);ap=Autopilot(model,data)
    try:
        ap.request([2,0],data,time.monotonic());end=time.monotonic()+5
        while ap.follower is None and time.monotonic()<end:ap.poll(time.monotonic());time.sleep(.01)
        assert ap.follower is not None
        now=time.monotonic();ap.last_refresh=now;ap.last_progress_time=now-9;ap.progress_origin=0
        np.testing.assert_array_equal(ap.command(data,0,0,now),[0,0,0])
        assert not ap.active and 'не продвигается' in ap.message
    finally:ap.close()


def test_running_follower_brakes_for_goal_and_corner_before_nearby_turn():
    grid=inflate(np.zeros((300,300),np.uint8),[-15,-15],.1,.38,0)
    f=PathFollower([[0,0],[14,0]],max_speed=2.4)
    assert f.command([0,0],0,grid,actual_speed=2)[0][0]>2
    assert f.command([12,0],0,grid,actual_speed=2)[0][0]<1.3
    corner=PathFollower([[0,0],[6,0],[6,8]],max_speed=2.4)
    assert corner.command([4.5,0],0,grid,actual_speed=2)[0][0]<1.0
