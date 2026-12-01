import json
import mujoco
import numpy as np
from .world_scene import compose_world,fpv_camera


def test_scene_attachment_preserves_robot_indices_and_has_independent_dynamics(tmp_path):
    source=tmp_path/'house.xml'
    source.write_text('''<mujoco><worldbody><geom type="plane" size="0 0 .1"/>
      <body name="door" pos="0 1 1"><joint name="hinge" axis="0 0 1" range="0 90"/>
      <geom type="box" size=".02 .4 1" mass="3"/></body>
      <body name="cup" pos="0 0 .5"><freejoint/><geom type="sphere" size=".04" mass=".1"/></body>
    </worldbody></mujoco>''')
    source.with_name('house_metadata.json').write_text(json.dumps({'objects':{'cup':{'category':'Cup'}}}))
    xml='''<mujoco><worldbody><geom type="plane" size="0 0 .1"/>
      <body name="torso_link" pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .2" mass="10"/>
      <body name="arm"><joint name="arm_joint"/><geom type="sphere" size=".05" mass="1"/></body></body>
      </worldbody><actuator><motor name="arm_joint" joint="arm_joint"/></actuator></mujoco>'''
    before=mujoco.MjModel.from_xml_string(xml)
    after,info=compose_world(xml,source,True)
    assert after.joint('arm_joint').qposadr==before.joint('arm_joint').qposadr
    assert after.actuator('arm_joint').id==before.actuator('arm_joint').id
    assert after.nq==before.nq+23
    assert info['houses']==2
    assert np.count_nonzero((after.geom_type==mujoco.mjtGeom.mjGEOM_PLANE)&((after.geom_contype|after.geom_conaffinity)!=0))==1
    data=mujoco.MjData(after);mujoco.mj_forward(after,data)
    np.testing.assert_allclose(data.xpos[after.body('house0_door').id],[6,0,1],atol=1e-12)
    np.testing.assert_allclose(data.xpos[after.body('house1_door').id],[6,18,1])
    scene=mujoco.MjvScene(after,maxgeom=100)
    pos=fpv_camera(scene,after,data)
    np.testing.assert_allclose(pos,[.13,0,1.34])
    for camera in scene.camera:
        np.testing.assert_allclose(camera.forward,[1,0,0])
        np.testing.assert_allclose(camera.up,[0,0,1])
        horizontal=2*np.arctan((camera.frustum_top-camera.frustum_bottom)/2/camera.frustum_near*960/540)
        assert abs(np.rad2deg(horizontal)-110)<1e-4


def test_follow_camera_stops_before_wall():
    from .world_scene import keep_camera_inside_room
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="box" pos="1 0 1" size=".1 2 1" group="3"/>
    </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,1];camera.distance=3
    scene=mujoco.MjvScene(model,maxgeom=10)
    for c in scene.camera:c.pos[:]=[3,0,1]
    assert keep_camera_inside_room(model,data,camera,scene)
    assert .4<camera.distance<.9


def test_fpv_camera_head_yaw_and_pitch_use_world_heading_once():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="torso_link" pos="0 0 1">
      <geom type="sphere" size=".1"/></body></worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    scene=mujoco.MjvScene(model,maxgeom=10)
    yaw=.6;pitch=.3
    fpv_camera(scene,model,data,width=1280,height=720,look=(yaw,pitch))
    expected=[np.cos(pitch)*np.cos(yaw),np.cos(pitch)*np.sin(yaw),np.sin(pitch)]
    for camera in scene.camera:
        np.testing.assert_allclose(camera.forward,expected,atol=1e-6)
        assert abs(np.dot(camera.forward,camera.up))<1e-6
        assert abs(np.linalg.norm(camera.up)-1)<1e-6


def test_third_person_target_follows_robot_up_platform():
    from .world_scene import follow_torso_camera
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="torso_link" pos="0 0 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
    data=mujoco.MjData(model);camera=mujoco.MjvCamera();camera.distance=2.7
    mujoco.mj_forward(model,data);follow_torso_camera(camera,model,data)
    original=camera.lookat.copy()
    data.qpos[:3]+=[4,3,1.5]
    mujoco.mj_forward(model,data);follow_torso_camera(camera,model,data)
    np.testing.assert_allclose(camera.lookat-original,[4,3,1.5])
    assert camera.distance==2.7


def test_follow_camera_clips_district_walls_and_ignores_hero_subtree():
    from .world_scene import keep_camera_inside_room
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="pelvis" pos="0 0 1"><geom type="sphere" size=".2" group="1"/>
        <body name="arm" pos=".35 0 0"><geom type="sphere" size=".1" group="1"/></body>
      </body><geom type="box" pos="1 0 1" size=".1 2 1" group="1"/>
    </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,1];camera.distance=3
    scene=mujoco.MjvScene(model,maxgeom=10)
    for c in scene.camera:c.pos[:]=[3,0,1]
    assert keep_camera_inside_room(model,data,camera,scene)
    np.testing.assert_allclose(camera.distance,.78,atol=1e-6)


def test_follow_camera_can_shorten_below_old_minimum_near_wall():
    from .world_scene import keep_camera_inside_room
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="box" pos=".25 0 1" size=".05 2 1" group="1"/>
    </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,1];camera.distance=3
    scene=mujoco.MjvScene(model,maxgeom=10)
    for c in scene.camera:c.pos[:]=[3,0,1]
    assert keep_camera_inside_room(model,data,camera,scene)
    assert .03<=camera.distance<.2


def test_follow_camera_protects_frame_edge_and_restores_unobstructed_view():
    from .world_scene import keep_camera_inside_room
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom type="box" pos="1 .12 1" size=".1 .03 1" group="1"/>
    </worldbody></mujoco>''')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    camera=mujoco.MjvCamera();camera.lookat[:]=[0,0,1];camera.distance=3
    scene=mujoco.MjvScene(model,maxgeom=10)
    for c in scene.camera:c.pos[:]=[3,0,1]
    assert keep_camera_inside_room(model,data,camera,scene)
    camera.lookat[:]=[0,2,1];camera.distance=3
    for c in scene.camera:c.pos[:]=[3,2,1]
    assert not keep_camera_inside_room(model,data,camera,scene)
    assert camera.distance==3
