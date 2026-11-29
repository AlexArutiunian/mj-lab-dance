"""Conserved-volume visual pouring, driven by actual simulated bottle/cup poses.

This is an animation model, not fluid dynamics. It never moves rigid bodies or
creates a grasp. Liquid leaves an inverted bottle; missed flow counts as spilled.
"""
import mujoco
import numpy as np


class BarPour:
    def __init__(self,model):
        self.model=model
        self.bottle=model.body('bar_bottle').id;self.glass=model.body('bar_glass').id
        self.mouth=model.site('bar_bottle_mouth').id;self.rim=model.site('bar_glass_rim').id
        self.reset()
    def reset(self):
        self.remaining_ml=500.;self.filled_ml=0.;self.spilled_ml=0.;self.flowing=False
        self.last_time=None
    def update(self,data):
        if self.last_time is None:self.last_time=data.time;return
        dt=max(0.,min(.1,data.time-self.last_time));self.last_time=data.time;self.flowing=False
        if dt==0:return
        axis=data.xmat[self.bottle].reshape(3,3)[:,2]
        tilt=-axis[2]
        if tilt<.15 or self.remaining_ml<=0:return
        amount=min(self.remaining_ml,65*tilt*dt);self.remaining_ml-=amount
        nozzle=data.site_xpos[self.mouth];rim=data.site_xpos[self.rim]
        upright=data.xmat[self.glass].reshape(3,3)[2,2]>.9
        # A vertical stream under gravity. No automatic aiming or liquid teleport.
        hits=upright and .015<nozzle[2]-rim[2]<.45 and np.linalg.norm(nozzle[:2]-rim[:2])<.036
        taken=min(amount,max(0.,180-self.filled_ml)) if hits else 0.
        self.filled_ml+=taken;self.spilled_ml+=amount-taken;self.flowing=bool(hits and taken>0)
    def state(self):
        return dict(remaining_ml=self.remaining_ml,filled_ml=self.filled_ml,spilled_ml=self.spilled_ml,flowing=self.flowing)


def draw_bar(scene,model,data,state):
    if not state:return
    def geom(kind,size,pos,mat,color):
        if scene.ngeom>=scene.maxgeom:return None
        g=scene.geoms[scene.ngeom];mujoco.mjv_initGeom(g,kind,np.asarray(size,float),np.asarray(pos,float),np.asarray(mat,float).ravel(),np.asarray(color,np.float32));scene.ngeom+=1;return g
    glass=model.body('bar_glass').id;rotation=data.xmat[glass].reshape(3,3)
    height=.115*np.clip(state['filled_ml']/180,0,1)
    if height>1e-5:
        pos=data.xpos[glass]+rotation@np.array([0,0,.009+height/2])
        geom(mujoco.mjtGeom.mjGEOM_CYLINDER,[.039,height/2,0],pos,rotation,[.08,.48,.86,.8])
    if state.get('flowing'):
        start=data.site_xpos[model.site('bar_bottle_mouth').id];end=data.site_xpos[model.site('bar_glass_rim').id].copy()
        end[:2]=start[:2]
        g=geom(mujoco.mjtGeom.mjGEOM_CAPSULE,[.003,.01,0],start,np.eye(3),[.18,.6,.95,.75])
        if g is not None:mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.003,start,end)
