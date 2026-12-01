import math
import mujoco
import numpy as np
from .npc_attention import visible, turn_command


def test_visibility_refuses_wall_and_accepts_target_body():
    for wall in ('', '<geom type="box" pos="1 0 1" size=".05 2 2"/>'):
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody>'+wall+
            '<body name="hero"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>'
            '<body name="npc" pos="2 0 1"><freejoint/><geom type="sphere" size=".2" mass="1"/></body>'
            '</worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert visible(model, data, np.array([0.,0,1]), np.array([2.,0,1]), model.body('hero').id, model.body('npc').id) == (not wall)


def test_turn_uses_bounded_velocity_and_shortest_angle_without_translation():
    command = turn_command([0,0], [1,0], 2*math.pi-.1)
    np.testing.assert_allclose(command, [0,0,.13], atol=1e-10)
    command = turn_command([0,0], [-1,0], 0)
    assert command[:2] == [0,0] and abs(command[2]) <= .45


def test_head_direction_selects_target_independently_of_torso_and_respects_pitch():
    from types import SimpleNamespace
    from .npc_attention import candidates
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody>'
        '<body name="pelvis" pos="0 0 .78"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>'
        '<body name="npc_walker_blue_pelvis" pos="2 0 .78"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>'
        '</worldbody></mujoco>')
    data = mujoco.MjData(model)
    # Hero torso points north; head looks east toward the resident.
    data.qpos[3:7] = [math.cos(math.pi/4), 0, 0, math.sin(math.pi/4)]
    mujoco.mj_forward(model, data)
    hero = SimpleNamespace(model=model, data=data, viewer_heading=0., viewer_pitch=0.)
    walkers = [dict(resident=SimpleNamespace(name='walker_blue'),controller=SimpleNamespace(root_q=7),fallen=False)]
    assert candidates(hero, walkers)[0] == 'walker_blue'
    hero.viewer_pitch = 1.2
    assert candidates(hero, walkers)[0] is None
    hero.viewer_heading = hero.viewer_pitch = None
    assert candidates(hero, walkers)[0] is None
