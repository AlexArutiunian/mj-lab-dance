"""MuJoCo collision geometry -> inflated 2D costmap -> library A*.

Grid search is python-pathfinding 1.0.23 (MIT), with no diagonal corner cutting.
This is a conservative flat-ground navigation map, not a footstep planner.
"""
from dataclasses import dataclass
import time
import cv2
import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt,label


@dataclass(frozen=True)
class Costmap:
    blocked: np.ndarray
    clearance: np.ndarray
    origin: np.ndarray
    resolution: float
    timestamp: float

    def cell(self,point):
        xy=np.floor((np.asarray(point)-self.origin)/self.resolution).astype(int)
        if xy.shape!=(2,) or not (0<=xy[0]<self.blocked.shape[1] and 0<=xy[1]<self.blocked.shape[0]):
            raise ValueError('Цель за границами карты')
        return int(xy[0]),int(xy[1])

    def world(self,cell):return self.origin+(np.asarray(cell)+.5)*self.resolution

    def free(self,point):
        try:x,y=self.cell(point);return not self.blocked[y,x]
        except ValueError:return False

    def segment_free(self,start,end):
        a=np.asarray(start);b=np.asarray(end)
        n=max(2,int(np.ceil(np.linalg.norm(b-a)/(self.resolution*.35)))+1)
        points=a+np.linspace(0,1,n)[:,None]*(b-a)
        indices=np.floor((points-self.origin)/self.resolution).astype(int)
        inside=(indices[:,0]>=0)&(indices[:,0]<self.blocked.shape[1])&(indices[:,1]>=0)&(indices[:,1]<self.blocked.shape[0])
        return bool(inside.all() and not self.blocked[indices[:,1],indices[:,0]].any())

    def segment_clearance(self,start,end):
        a=np.asarray(start);b=np.asarray(end)
        n=max(2,int(np.ceil(np.linalg.norm(b-a)/(self.resolution*.35)))+1)
        points=a+np.linspace(0,1,n)[:,None]*(b-a)
        indices=np.floor((points-self.origin)/self.resolution).astype(int)
        return float(self.clearance[indices[:,1],indices[:,0]].min())


def inflate(occupied,origin,resolution,radius,timestamp):
    # Include a conservative half-cell discretisation allowance.
    distance=distance_transform_edt(~occupied.astype(bool))*resolution
    blocked=distance<=radius+.75*resolution
    blocked[[0,-1],:]=True;blocked[:,[0,-1]]=True
    return Costmap(blocked,distance,np.asarray(origin,float),resolution,timestamp)


class SceneCostmap:
    def __init__(self,model,data,resolution=.15,radius=.38,bounds=None,height=(.12,1.55)):
        if bounds is None:
            try:model.geom('district_road')
            except KeyError:bounds=(-26,-24,30,142)
            else:
                from .district_layout import NAVIGATION_BOUNDS
                bounds=NAVIGATION_BOUNDS
        self.model=model;self.resolution=resolution;self.radius=radius;self.height=height
        self.origin=np.asarray(bounds[:2],float)
        self.shape=tuple(np.ceil((np.asarray(bounds[2:])-self.origin)/resolution).astype(int)[::-1])
        try:robot=model.body('pelvis').id
        except KeyError:robot=-1
        collide=((model.geom_contype|model.geom_conaffinity)!=0)&(model.geom_type!=mujoco.mjtGeom.mjGEOM_PLANE)
        collide&=model.body_rootid[model.geom_bodyid]!=robot
        self.ids=np.flatnonzero(collide)
        self.dynamic=model.body_weldid[model.geom_bodyid[self.ids]]!=0
        self.aabb=model.geom_aabb[self.ids].copy()
        self.corners=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        self.static=np.zeros(self.shape,np.uint8)
        self._rasterize(self.static,*self.snapshot(data),~self.dynamic)

    def snapshot(self,data):
        return data.geom_xpos[self.ids].copy(),data.geom_xmat[self.ids].reshape(-1,3,3).copy()

    def _rasterize(self,grid,positions,rotations,mask):
        ids=np.flatnonzero(mask)
        local=self.aabb[ids,:3,None]+self.aabb[ids,3:,None]*self.corners.T[None]
        points=positions[ids,:,None]+rotations[ids]@local
        z=points[:,2,:]
        visible=(z.max(axis=1)>self.height[0])&(z.min(axis=1)<self.height[1])
        for points_ in points[visible]:
            xy=points_[:2].T
            if (xy.max(0)<self.origin).any() or (xy.min(0)>self.origin+np.array(self.shape[::-1])*self.resolution).any():continue
            cells=np.floor((xy-self.origin)/self.resolution).astype(np.int32)
            cv2.fillConvexPoly(grid,cv2.convexHull(cells),1)

    def build(self,snapshot,timestamp,radius=None):
        occupied=self.static.copy();self._rasterize(occupied,*snapshot,self.dynamic)
        return inflate(occupied,self.origin,self.resolution,self.radius if radius is None else radius,timestamp)


def plan_path(costmap,start,goal,time_limit=1.5):
    from pathfinding.core.diagonal_movement import DiagonalMovement
    from pathfinding.core.grid import Grid
    from pathfinding.finder.a_star import AStarFinder
    begin=time.perf_counter()
    if not costmap.free(start):raise ValueError('Робот слишком близко к препятствию')
    if not costmap.free(goal):raise ValueError('Цель занята или проход слишком узкий')
    start_cell=costmap.cell(start);goal_cell=costmap.cell(goal)
    clearance=np.maximum(0,costmap.clearance-.38)
    weights=np.where(costmap.blocked,0,1+1.5*np.exp(-clearance/.6))
    components,_=label(~costmap.blocked)
    if components[start_cell[1],start_cell[0]]!=components[goal_cell[1],goal_cell[0]]:
        raise ValueError('Нет пути: закрытая дверь или препятствие')
    # Search the complete grid: a successful cropped search need not be globally
    # cheapest. Library A* uses an admissible octile heuristic and weight=1.
    lo=np.zeros(2,dtype=int);hi=np.array(costmap.blocked.shape[::-1])-1
    grid=Grid(matrix=weights[lo[1]:hi[1]+1,lo[0]:hi[0]+1])
    finder=AStarFinder(diagonal_movement=DiagonalMovement.only_when_no_obstacle,time_limit=time_limit)
    try:nodes,runs=finder.find_path(grid.node(*(np.asarray(start_cell)-lo)),grid.node(*(np.asarray(goal_cell)-lo)),grid)
    except Exception as error:
        if type(error).__module__.startswith('pathfinding'):raise ValueError('Поиск маршрута превысил лимит времени') from error
        raise
    if not nodes:raise ValueError('Нет пути: закрытая дверь или препятствие')
    raw=np.array([costmap.world(np.array([n.x,n.y])+lo) for n in nodes])
    raw=np.vstack((start,raw,goal))
    # Line-of-sight string pulling, always checked against the inflated grid.
    indices=np.floor((raw-costmap.origin)/costmap.resolution).astype(int)
    raw_clearance=costmap.clearance[indices[:,1],indices[:,0]]
    path=[raw[0]];index=0
    while index<len(raw)-1:
        far=index+1;original=min(raw_clearance[index],raw_clearance[index+1])
        for candidate in range(index+2,len(raw)):
            original=min(original,raw_clearance[candidate])
            if costmap.segment_free(raw[index],raw[candidate]) and costmap.segment_clearance(raw[index],raw[candidate])>=original-.02:far=candidate
            else:break
        path.append(raw[far]);index=far
    path=np.asarray(path)
    if not all(costmap.segment_free(a,b) for a,b in zip(path,path[1:])):raise RuntimeError('Invalid path segment')
    return path,dict(planning_ms=(time.perf_counter()-begin)*1000,expanded=runs,length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()))
