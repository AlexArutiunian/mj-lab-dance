"""Reuse sorter's DexPilot solvers; no DDS/controller imports."""
import os
from pathlib import Path
import numpy as np
from .replay_sorter_ik import XR_TO_ROBOT,hand_rotation

# Model hand -> G1 wrist frame: fingers along +X, pinky->index along +Z.
MOUNTS={'left':np.array([[0.,-1,0],[1,0,0],[0,0,1]]),
        'right':np.array([[0.,-1,0],[-1,0,0],[0,0,-1]])}
FINGER_NAMES=[side+'_'+name+'_joint' for side in ['L','R'] for name in
              ['index_proximal','index_intermediate','middle_proximal','middle_intermediate',
               'pinky_proximal','pinky_intermediate','ring_proximal','ring_intermediate',
               'thumb_proximal_yaw','thumb_proximal_pitch','thumb_intermediate','thumb_distal']]


class InspireRetargeter:
    def __init__(self,sorter):
        from teleop.robot_control.hand_retargeting import HandRetargeting,HandType
        old=Path.cwd()
        try:
            os.chdir(Path(sorter)/'teleop')
            self.engine=HandRetargeting(HandType.INSPIRE_HAND)
        finally:os.chdir(old)
        self.names=[]
        for side in ['left','right']:
            solver=getattr(self.engine,side+'_retargeting')
            # dex-retargeting defaults to a 1e-3 rad bound relaxation. Mimic
            # multipliers amplify it; command coordinates must respect URDF.
            solver.optimizer.set_joint_limit(solver.joint_limits,epsilon=0.)
            self.names.extend(getattr(self.engine,side+'_retargeting_joint_names'))
        if self.names!=FINGER_NAMES:raise ValueError('Inspire joint order changed: update the transport schema explicitly')

    def step(self,values):
        result=[]
        for side,start in [('left',27),('right',102)]:
            hand=values[start:start+75].reshape(25,3) @ XR_TO_ROBOT.T
            local=(hand-hand[0]) @ hand_rotation(values,side) @ MOUNTS[side]
            indices=getattr(self.engine,side+'_indices')
            reference=local[indices[1,:]]-local[indices[0,:]]
            solver=getattr(self.engine,side+'_retargeting')
            q=solver.retarget(reference)
            if not np.isfinite(q).all():raise ValueError('Non-finite finger solution')
            result.extend(q)
        return np.asarray(result)
