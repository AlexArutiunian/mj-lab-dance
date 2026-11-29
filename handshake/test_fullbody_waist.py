"""Synthetic independent waist-axis checks for the camera body solver."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .retarget_core import Retargeter


def standing_points():
    points=np.zeros((33,3))
    for sign,ids in [(1,[11,13,15,23,25,27,29,31]),(-1,[12,14,16,24,26,28,30,32])]:
        for idx,xyz in zip(ids,[[0,sign*.15,1.2],[.1,sign*.15,1.],[.3,sign*.15,1.],
                                [0,sign*.09,.8],[0,sign*.09,.4],[0,sign*.09,.08],
                                [-.05,sign*.09,.02],[.15,sign*.09,.02]]):points[idx]=xyz
    return points


class WaistTests(unittest.TestCase):
    def test_body_collision_solver_uses_and_keeps_external_arm_positions(self):
        engine=Retargeter('handshake_runs/selected_demo/selection.json',iterations=2,body_only=True)
        arms={side+'_'+joint+'_joint':value for side,sign in [('left',1),('right',-1)]
              for joint,value in [('shoulder_pitch',-.5),('shoulder_roll',sign*.2),
                                  ('shoulder_yaw',0),('elbow',1.),('wrist_roll',0),
                                  ('wrist_pitch',0),('wrist_yaw',0)]}
        camera=standing_points()@engine.camera_to_world.T
        limits_after_first=None
        for _ in range(4):
            q,_=engine.step(camera,arm_positions=arms)
            if limits_after_first is None:limits_after_first=len(engine.gmr.ik_limits)
            self.assertEqual(len(engine.gmr.ik_limits),limits_after_first)
            for name,value in arms.items():
                self.assertAlmostEqual(q[engine.gmr.model.joint(name).qposadr[0]],value,places=6)
        self.assertTrue(engine.arm_lock_added)

    def test_infeasible_frame_rolls_back_and_next_frame_can_recover(self):
        from unittest.mock import patch
        import mink
        engine=Retargeter('handshake_runs/selected_demo/selection.json',body_only=True)
        before=engine.gmr.configuration.data.qpos.copy()
        camera=standing_points()@engine.camera_to_world.T
        def failed(*args,**kwargs):
            engine.gmr.configuration.data.qpos[2]=99
            raise mink.NoSolutionFound('daqp')
        with patch.object(engine.gmr,'retarget',side_effect=failed):
            q,report=engine.step(camera)
        self.assertTrue(report['rejected'])
        np.testing.assert_allclose(q,before)
        np.testing.assert_allclose(engine.gmr.configuration.data.qpos,before)
        q,report=engine.step(camera)
        self.assertFalse(report.get('rejected',False))
        self.assertTrue(np.isfinite(q).all())

    def test_three_independent_waist_axes(self):
        results={}
        for axis in ['yaw','roll','pitch']:
            engine=Retargeter('handshake_runs/selected_demo/selection.json',iterations=2,body_only=True)
            points=standing_points()
            rotation=Rotation.from_euler(dict(yaw='z',roll='x',pitch='y')[axis],.2).as_matrix()
            upper=[11,12,13,14,15,16]
            points[upper]=(points[upper]-[0,0,.8])@rotation.T+[0,0,.8]
            camera=points@engine.camera_to_world.T
            for _ in range(15):q,_=engine.step(camera)
            address=engine.gmr.model.joint('waist_'+axis+'_joint').qposadr[0]
            results[axis]=float(q[address])
            self.assertGreater(q[address],.15,axis)
            self.assertLess(q[address],.25,axis)
        print('Independent 0.2 rad waist commands:',results,flush=True)

    def test_raised_foot_pitch_is_preserved(self):
        engine=Retargeter('handshake_runs/selected_demo/selection.json',body_only=True,track_feet=True)
        points=standing_points()
        points[27,2]=.28;points[29,2]=.22
        points[31]=[.15,.09,.30];points[1]=[.15,.13,.30]
        points[32]=[.15,-.09,.02];points[2]=[.15,-.13,.02]
        pose=engine.targets(points@engine.camera_to_world.T)
        left=Rotation.from_quat(pose['la'][1][[1,2,3,0]]).as_matrix()
        right=Rotation.from_quat(pose['ra'][1][[1,2,3,0]]).as_matrix()
        self.assertGreater(left[2,0],.3)
        self.assertAlmostEqual(right[2,0],0.,places=6)
        self.assertAlmostEqual(np.linalg.det(left),1.,places=6)

    def test_lower_ankle_does_not_force_a_raised_heel_flat(self):
        engine=Retargeter('handshake_runs/selected_demo/selection.json',body_only=True,track_feet=True)
        points=standing_points()
        points[29]=[-.05,.09,.14]
        points[31]=[.15,.09,.02];points[1]=[.15,.13,.02]
        points[28,2]=.10
        points[2]=[.15,-.13,.02]
        pose=engine.targets(points@engine.camera_to_world.T)
        left=Rotation.from_quat(pose['la'][1][[1,2,3,0]]).as_matrix()
        self.assertLess(left[2,0],-.4)
        self.assertAlmostEqual(np.linalg.det(left),1.,places=6)


if __name__=='__main__':unittest.main()
