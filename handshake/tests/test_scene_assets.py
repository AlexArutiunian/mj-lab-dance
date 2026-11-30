from pathlib import Path
import tempfile
import unittest
import mujoco
import numpy as np
from handshake.scene_assets import deduplicate_meshes
from handshake.visual_kinematics import VisualKinematics


class SceneTests(unittest.TestCase):
    def test_mesh_sharing_preserves_mass_contacts_and_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'tetra.obj'
            path.write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n')
            spec=mujoco.MjSpec.from_string(f'''<mujoco><asset><mesh name="a" file="{path}"/><mesh name="b" file="{path}"/></asset><worldbody><geom type="plane" size="0 0 .1"/><body pos="0 0 .2"><freejoint/><geom type="mesh" mesh="a" mass="1"/></body><body pos="1 0 .2"><freejoint/><geom type="mesh" mesh="b" mass="1"/></body></worldbody></mujoco>''')
            original=spec.compile();result=deduplicate_meshes(spec);shared=spec.compile()
            self.assertEqual(result['removed_meshes'],1);self.assertEqual(shared.nmesh,1)
            np.testing.assert_array_equal(original.body_mass,shared.body_mass)
            da=mujoco.MjData(original);db=mujoco.MjData(shared)
            for _ in range(100):
                mujoco.mj_step(original,da);mujoco.mj_step(shared,db)
                np.testing.assert_allclose(da.qpos,db.qpos,atol=1e-12)
                np.testing.assert_allclose(da.qvel,db.qvel,atol=1e-12)
                self.assertEqual(da.ncon,db.ncon)
    def test_visual_cache_is_bounded_and_does_not_touch_physics(self):
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1" mass="1"/><body pos="0 0 .2"><joint/><geom type="sphere" size=".1" mass="1"/></body></body></worldbody></mujoco>')
        d=mujoco.MjData(m);initial=d.qpos.copy()
        def pose(t):return np.r_[t,0,1,1,0,0,0,t]
        cache=VisualKinematics(m,[7],pose,period=1,rate=50,capacity=3)
        positions,quat=cache.at(.2);self.assertFalse(positions.flags.writeable)
        self.assertIs(cache.at(.2)[0],positions)
        direct=mujoco.MjData(m);direct.qpos[:]=pose(.2);mujoco.mj_kinematics(m,direct)
        np.testing.assert_allclose(positions,direct.xpos)
        for t in [.3,.4,.5]:cache.at(t)
        self.assertEqual(len(cache.cache),3)
        np.testing.assert_array_equal(d.qpos,initial)

if __name__=='__main__':unittest.main()
