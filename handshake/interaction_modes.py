"""Head-directed viewing and optional carrying locomotion, simulation only."""
import numpy as np


def wrap_angle(value):return float(np.arctan2(np.sin(value),np.cos(value)))


class HeadHeadingSteering:
    """One virtual heading for the camera and gaze steering.

    Camera follows HMD yaw/pitch. When walking follows that heading, body yaw
    does not get added a second time. Ordinary/manual turns move the virtual
    heading with the robot. Looking around while idle never commands a turn.
    """
    def __init__(self):
        self.yaw=0.;self.pitch=0.;self.enabled=False;self.received=-np.inf
        self.base=None;self.pitch_zero=0.;self.last_robot=None
    def update(self,yaw,enabled,now,pitch=0.):
        if not np.isfinite([yaw,pitch]).all():return False
        if now-self.received>1.:self.base=None
        self.yaw=wrap_angle(yaw);self.pitch=float(pitch)
        self.enabled=bool(enabled);self.received=now;return True
    def recenter(self,robot_yaw):
        if not np.isfinite(self.received):
            self.base=None;return
        self.base=robot_yaw-self.yaw;self.pitch_zero=self.pitch;self.last_robot=robot_yaw
    def reset(self):
        # Mode/pause changes preserve the current view; only explicit recenter
        # changes its neutral direction.
        self.last_robot=None
    def view(self,robot_yaw,now,carry,manual_turn=0.,follow_body=True):
        if self.received==-np.inf:return None
        if self.base is None:self.recenter(robot_yaw)
        if self.last_robot is None:self.last_robot=robot_yaw
        active=carry and self.enabled and now-self.received<=.3 and abs(manual_turn)<=.1
        if follow_body and not active:self.base+=wrap_angle(robot_yaw-self.last_robot)
        self.last_robot=robot_yaw
        return wrap_angle(self.base+self.yaw),float(np.clip(self.pitch-self.pitch_zero,-np.deg2rad(80),np.deg2rad(80)))
    def command(self,manual,robot_yaw,now,carry):
        result=np.asarray(manual,float).copy()
        look=self.view(robot_yaw,now,carry,result[2])
        if look is None or not carry or not self.enabled or now-self.received>.3:return result
        if np.linalg.norm(result[:2])<.05 or abs(result[2])>.1:return result
        error=wrap_angle(look[0]-robot_yaw)
        dead=np.deg2rad(4)
        result[2]=np.clip(1.5*np.sign(error)*max(abs(error)-dead,0),-.6,.6)
        return result
