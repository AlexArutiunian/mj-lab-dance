"""Coordinate regressions independent of the heavyweight IK environment."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .replay_sorter_ik import proportional_targets, hand_rotation


class SorterMappingTests(unittest.TestCase):
    def fixture(self):
        row=np.zeros(177);row[:3]=[0,1.6,0]
        camera=np.zeros((70,3));camera[5]=[.2,1.3,0];camera[6]=[-.2,1.3,0]
        names=[];frames=[]
        for side,sign,eo,wo,ho in [('left',1,7,13,27),('right',-1,10,20,102)]:
            row[eo:eo+3]=[sign*.2,1.1,-.15]
            row[wo:wo+3]=[sign*.2,1.1,-.4]
            camera[7 if side=='left' else 8]=row[eo:eo+3]
            camera[62 if side=='left' else 41]=row[wo:wo+3]
            camera[9 if side=='left' else 10]=[sign*.15,.9,0]
            hand=row[ho:ho+75].reshape(25,3)
            hand[:]=row[wo:wo+3];hand[11]+=[0,0,-.08]
            hand[6]+=[.025,0,-.06];hand[21]+=[-.025,0,-.06]
            for suffix,position in [('_shoulder_pitch_link',[0,sign*.1,.3]),
                                    ('_elbow_link',[0,sign*.1,.1]),
                                    ('_wrist_yaw_link',[.18,sign*.1,.1])]:
                names.append(side+suffix);frames.append(SimpleNamespace(translation=np.array(position)))
        model=SimpleNamespace(getFrameId=lambda name:names.index(name))
        return row,camera,model,SimpleNamespace(oMf=frames)

    def test_camera_extrinsics_do_not_change_arm_targets(self):
        row,camera,model,neutral=self.fixture()
        reference=proportional_targets(row,camera,dict(rotation=np.eye(3),translation_m=np.zeros(3)),model,neutral)
        rotation=Rotation.from_euler('xyz',[.4,-.2,1.1]).as_matrix()
        translation=np.array([.8,-.3,2.4])
        transformed=camera@rotation.T+translation
        result=proportional_targets(row,transformed,dict(rotation=rotation,translation_m=translation),model,neutral)
        np.testing.assert_allclose(result,reference,atol=1e-12)

    def test_hand_axes_are_proper_rotations(self):
        row,*_=self.fixture()
        for side in ['left','right']:
            rotation=hand_rotation(row,side)
            np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rotation),1.)
            np.testing.assert_allclose(rotation[:,0],[1,0,0],atol=1e-12)

    def test_quest_recenter_does_not_turn_forward_reach_sideways(self):
        row,camera,model,neutral=self.fixture()
        calibration=dict(rotation=np.eye(3),translation_m=np.zeros(3))
        reference=proportional_targets(row,camera,calibration,model,neutral,full_torso=True,align_tracking=True)
        moved=row.copy();rotation=Rotation.from_euler('y',1.2).as_matrix();offset=np.array([.7,.1,-1.3])
        for start in [0,7,10,13,20]:moved[start:start+3]=row[start:start+3]@rotation.T+offset
        for start in [27,102]:moved[start:start+75]=(row[start:start+75].reshape(25,3)@rotation.T+offset).reshape(-1)
        result=proportional_targets(moved,camera,calibration,model,neutral,full_torso=True,align_tracking=True)
        np.testing.assert_allclose(result,reference,atol=1e-12)


if __name__=='__main__':unittest.main()
