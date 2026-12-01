"""Visual-head cache must survive scene reordering without hiding other actors."""
from types import SimpleNamespace
import unittest
import mujoco
from .desktop_players import SceneGeomHider


def geom(i):
    return SimpleNamespace(objtype=mujoco.mjtObj.mjOBJ_GEOM,objid=i,rgba=[1,1,1,1])


class SceneGeomHiderTest(unittest.TestCase):
    def test_reorder_same_size_and_new_objects(self):
        scene=SimpleNamespace(ngeom=3,geoms=[geom(10),geom(20),geom(30)])
        h=SceneGeomHider([20]);h.hide(scene)
        self.assertEqual([g.rgba[3] for g in scene.geoms],[1,0,1])
        scene.geoms=[geom(20),geom(30),geom(10)];h.hide(scene)
        self.assertEqual([g.rgba[3] for g in scene.geoms],[0,1,1])
        scene.geoms=[geom(30),geom(10)];scene.ngeom=2;h.hide(scene)
        self.assertTrue(all(g.rgba[3]==1 for g in scene.geoms))
        scene.geoms.append(geom(20));scene.ngeom=3;h.hide(scene)
        self.assertEqual([g.rgba[3] for g in scene.geoms],[1,1,0])

    def test_warm_cache_does_not_scan_city(self):
        class Geoms(list):
            def __getitem__(self,key):
                if isinstance(key,slice):raise AssertionError('Full scene scan')
                return super().__getitem__(key)
        scene=SimpleNamespace(ngeom=10000,geoms=[geom(i) for i in range(10000)])
        h=SceneGeomHider([4,8]);h.hide(scene)
        scene.geoms=Geoms(scene.geoms)
        scene.geoms[4].rgba[3]=scene.geoms[8].rgba[3]=1
        h.hide(scene)
        self.assertEqual(scene.geoms[4].rgba[3],0)
        self.assertEqual(scene.geoms[8].rgba[3],0)
        self.assertEqual(scene.geoms[9].rgba[3],1)


if __name__=='__main__':unittest.main()
