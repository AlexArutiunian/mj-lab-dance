import mujoco
import numpy as np
from .scene_style import floor_and_sky


def test_scene_style_keeps_physics_and_original_contact_parameters():
    xml='''<mujoco><asset><texture type="skybox" builtin="flat" rgb1="0 0 0" width="32" height="32"/></asset>
    <worldbody><geom name="floor" type="plane" size="0 0 .1" friction=".9 .02 .001"/>
    <body pos="0 0 1"><freejoint/><geom name="robot" type="box" size=".1 .1 .1" mass="2"/></body></worldbody></mujoco>'''
    before=mujoco.MjModel.from_xml_string(xml);after=mujoco.MjModel.from_xml_string(floor_and_sky(xml))
    assert (before.nq,before.nv,before.nbody)==(after.nq,after.nv,after.nbody)
    np.testing.assert_array_equal(before.body_mass,after.body_mass)
    np.testing.assert_array_equal(before.body_inertia,after.body_inertia)
    for name in ['floor','robot']:
        a=before.geom(name).id;b=after.geom(name).id
        np.testing.assert_array_equal(before.geom_friction[a],after.geom_friction[b])
        assert before.geom_contype[a]==after.geom_contype[b]
        assert before.geom_conaffinity[a]==after.geom_conaffinity[b]
    assert after.geom('teleop_origin_x').contype==0 and after.geom('teleop_origin_x').conaffinity==0
