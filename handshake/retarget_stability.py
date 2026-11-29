"""Causal input stabilization for offline comparison; no future frames."""
import numpy as np
from scipy.spatial.transform import Rotation
from .live_filter import JointFilter


def sole_orientation_blend(foot_heights,all_sole_heights):
    """Preserve heel/toe support and airborne tilt; flatten only a level sole.

    Heights are gravity-aligned metric coordinates, with arbitrary origin.
    The lowest observed sole point is a floor proxy, not a contact sensor.
    """
    lift=float(np.max(foot_heights)-np.min(all_sole_heights))
    return float(np.clip((lift-.025)/.06,0,1))


class CameraPoseFilter:
    def __init__(self):self.filter=JointFilter(min_cutoff=3.,beta=15.)
    def __call__(self,points,timestamp):
        points=np.asarray(points,dtype=float)
        root=(points[9]+points[10])*.5
        return self.filter(points-root,timestamp)+root


class TrackingAlignment:
    def __init__(self):
        self.filter=JointFilter(min_cutoff=.7,beta=.15)
        self.previous=None

    def __call__(self,points,values,timestamp):
        from .replay_sorter_ik import XR_TO_ROBOT
        source=points[[7,8,62,41]]
        target=np.stack([values[7:10],values[10:13],values[13:16],values[20:23]]) @ XR_TO_ROBOT.T
        a=source-source.mean(0);b=target-target.mean(0)
        spread=np.sum(a[:,:2]**2)
        if spread<.005:raise ValueError('Insufficient spread for tracking alignment')
        yaw=np.arctan2(np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0]),np.sum(a[:,:2]*b[:,:2]))
        if self.previous is not None:yaw=self.previous+np.arctan2(np.sin(yaw-self.previous),np.cos(yaw-self.previous))
        self.previous=yaw
        angle=float(self.filter(np.array([yaw]),timestamp)[0])
        rotation=Rotation.from_euler('z',angle).as_matrix()
        return (points-source.mean(0)) @ rotation.T+target.mean(0)
