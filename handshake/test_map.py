import json
import numpy as np
import time
import threading
from pathlib import Path
import pytest
from .map_features import build_features
from .map_server import read_state,create_server


def test_floor_polygon_uses_the_same_rotation_and_entrance_offset_as_physics(tmp_path):
    (tmp_path/'train_3.json').write_text(json.dumps({'rooms':[{'roomType':'Kitchen','floorPolygon':[{'x':0,'z':0},{'x':4,'z':0},{'x':4,'z':6},{'x':0,'z':6}]}]}))
    (tmp_path/'train_3_metadata.json').write_text(json.dumps({'objects':{'entry':{'category':'Doorway','room_id':1}}}))
    (tmp_path/'train_3_ceiling.xml').write_text('<mujoco><worldbody><body name="entry" pos="2 0 1"/></worldbody></mujoco>')
    features=build_features(tmp_path,district=False)['features']
    rooms=[f for f in features if f['properties']['kind']=='room']
    np.testing.assert_allclose(rooms[0]['geometry']['coordinates'][0],[[5,2],[5,-2],[11,-2],[11,2],[5,2]],atol=1e-12)
    assert rooms[1]['geometry']['coordinates'][0][0]==[5,20]
    doors=[f for f in features if f['properties']['kind']=='door']
    assert doors[0]['geometry']['coordinates']==[5,0]


def test_stale_missing_or_nonfinite_pose_never_creates_a_robot_marker(tmp_path):
    path=tmp_path/'state.json';assert not read_state(path)['fresh']
    raw=dict(timestamp=time.monotonic(),pose_xy=[3,27],heading_rad=.5,paused=True)
    path.write_text(json.dumps(raw));assert read_state(path)['pose_xy']==[3,27]
    raw['timestamp']-=5;path.write_text(json.dumps(raw));assert read_state(path)['pose_xy'] is None
    raw.update(timestamp=time.monotonic(),heading_rad=float('nan'));path.write_text(json.dumps(raw));assert not read_state(path)['fresh']


def test_leaflet_browser_map_layers_location_buttons_and_heading(tmp_path):
    pytest.importorskip('playwright.sync_api')
    from playwright.sync_api import sync_playwright
    source=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3.json'
    if not source.exists():pytest.skip('Local scene assets not installed')
    status=tmp_path/'status.json'
    raw=dict(timestamp=time.monotonic(),pose_xy=[3,27],heading_rad=0,paused=False,crowd=dict(extra_residents=[dict(name='dog',robot='go2_him',xy=[1,74]),dict(name='big_dog',robot='b2',xy=[1,34]),dict(name='wheels',robot='go2w',xy=[-1,52])]))
    status.write_text(json.dumps(raw))
    server=create_server(0,build_features(),status);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel='chrome',headless=True,args=['--disable-gpu'])
            try:
                page=browser.new_page(viewport=dict(width=900,height=1100));errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(f'http://127.0.0.1:{server.server_port}/');page.wait_for_function('window.mapReady===true && robot!==null')
                assert page.evaluate('L.version')=='1.9.4'
                assert page.evaluate('rooms.getLayers().length')==16
                assert page.evaluate('robot.getLatLng().lat')==27
                assert page.evaluate('robot.getLatLng().lng')==3
                assert page.evaluate("neighbours.dog.getTooltip().getContent()")=='Go2 · HIMLoco'
                assert page.evaluate("neighbours.big_dog.getTooltip().getContent()")=='B2 · патруль'
                assert page.evaluate("neighbours.wheels.getTooltip().getContent()")=='Go2W · колёсный курьер'
                assert '90deg' in page.locator('.robot-arrow').get_attribute('style')
                page.get_by_role('button',name='Кафе и бар',exact=True).click()
                page.wait_for_function('Math.abs(g1Map.getCenter().lat-91)<.01 && Math.abs(g1Map.getCenter().lng-16)<.01')
                assert int(page.evaluate("getComputedStyle(map.getPane('basemap')).zIndex"))<int(page.evaluate("getComputedStyle(map.getPane('overlayPane')).zIndex"))
                page.goto(f'http://127.0.0.1:{server.server_port}/?panel=1');page.wait_for_function('window.mapReady===true')
                assert not page.locator('nav').is_visible()
                exported=set()
                for index in (0,1,2,3):
                    page.evaluate('i=>g1SelectDistrictByIndex(i)',index)
                    entries=page.evaluate('g1MapTargets()')
                    assert 4<len(entries)<=16
                    assert len({row['index'] for row in entries})==len(entries)
                    exported.update(row['index'] for row in entries if row['index']<1000)
                    rects=sorted([row['rect'] for row in entries],key=lambda r:(r[1],r[0]))
                    for i,a in enumerate(rects):
                        for b in rects[i+1:]:assert a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1]
                assert len(exported)==page.evaluate('Object.keys(goalTargets).length')
                assert page.locator('[data-target-id="warehouse"]').is_visible()
                assert page.locator('.leaflet-tooltip.place').count()==0
                assert not errors
            finally:browser.close()
    finally:server.shutdown();server.server_close();thread.join(timeout=2)
