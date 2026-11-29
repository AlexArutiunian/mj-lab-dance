"""Simulation-only A* navigation and regulated pure-pursuit velocity commands.

The policy still computes every robot motor action. No root forces, qpos writes,
teleports or automatic door-opening are used by this module.
"""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from .navigation_costmap import SceneCostmap,plan_path


def wrap(angle):return float(np.arctan2(np.sin(angle),np.cos(angle)))


class PathFollower:
    def __init__(self,path,max_speed=.35,lookahead=.8,tolerance=.35):
        self.path=np.asarray(path,float);self.max_speed=max_speed;self.lookahead=lookahead;self.tolerance=tolerance
        self.lengths=np.linalg.norm(np.diff(self.path,axis=0),axis=1)
        self.cumulative=np.r_[0,np.cumsum(self.lengths)];self.progress=0.

    def project(self,xy):
        starts=self.path[:-1];vectors=np.diff(self.path,axis=0)
        fractions=np.clip(np.sum((xy-starts)*vectors,axis=1)/np.maximum(self.lengths**2,1e-10),0,1)
        projected=starts+vectors*fractions[:,None]
        index=int(np.argmin(np.linalg.norm(projected-xy,axis=1)))
        self.progress=max(self.progress,self.cumulative[index]+fractions[index]*self.lengths[index])
        return self.cumulative[-1]-self.progress

    def point_at(self,distance):
        i=int(np.clip(np.searchsorted(self.cumulative,distance,side='right')-1,0,len(self.lengths)-1))
        f=np.clip((distance-self.cumulative[i])/max(self.lengths[i],1e-10),0,1)
        return self.path[i]+f*(self.path[i+1]-self.path[i])

    def command(self,xy,yaw,costmap,reference_heading=None,actual_speed=0.):
        xy=np.asarray(xy,float);remaining=self.project(xy)
        if np.linalg.norm(xy-self.path[-1])<self.tolerance:return np.zeros(3),'arriving'
        lookahead=self.lookahead+(min(abs(actual_speed),2.4)*.45 if self.max_speed>.5 else 0.)
        carrot=self.point_at(min(self.cumulative[-1],self.progress+lookahead))
        delta=carrot-xy;heading=np.arctan2(delta[1],delta[0]);angle=wrap(heading-yaw)
        error=wrap(heading-(yaw if reference_heading is None else reference_heading))
        if abs(angle)>.6:return np.array([0,0,np.clip(.9*error,-.4,.4)]),'turning'
        # Coulter pure-pursuit curvature; regulate speed in curves and near walls.
        lateral=-np.sin(yaw)*delta[0]+np.cos(yaw)*delta[1]
        curvature=2*lateral/max(float(delta@delta),.05)
        speed=min(self.max_speed,max(.12,.65*remaining))/(1+.65*abs(curvature))
        try:
            x,y=costmap.cell(xy);clear=costmap.clearance[y,x]
            speed*=np.clip((clear-.38)/.6,.45,1)
        except ValueError:return np.zeros(3),'blocked'
        if self.max_speed>.5:
            # Brake before arrival and upcoming corners. 0.45m/s² is deliberately
            # below Navigation's 0.8m/s² command slew, leaving response margin.
            speed=min(speed,np.sqrt(2*.45*max(0.,remaining-self.tolerance)))
            speed=min(speed,max(.18,1.5*max(0.,clear-.48)))
            for i in range(1,len(self.path)-1):
                distance=self.cumulative[i]-self.progress
                if distance<=0:continue
                a=self.path[i]-self.path[i-1];b=self.path[i+1]-self.path[i]
                angle=np.arccos(np.clip(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-9),-1,1))
                if angle>.3:speed=min(speed,np.sqrt(.35**2+2*.45*max(0.,distance-.8)))
        speed=min(speed,.4/max(abs(curvature),1e-9))
        turn=float(np.clip(speed*curvature,-.4,.4))
        # Prevent winding the neural planner's desired heading far ahead of the
        # measured body when its physical turning response is delayed.
        if reference_heading is not None:
            ahead=wrap(reference_heading-yaw)
            if np.sign(ahead)==np.sign(turn) and abs(ahead)>.25:turn=0.
        command=np.array([speed,0,turn])
        if not self.arc_free(xy,yaw,command,costmap):return np.zeros(3),'blocked'
        return command,'following'

    @staticmethod
    def arc_free(xy,yaw,command,costmap,seconds=1.4):
        point=np.asarray(xy,float).copy();angle=float(yaw)
        for _ in range(int(seconds/.1)):
            point+=.1*command[0]*np.array([np.cos(angle),np.sin(angle)]);angle+=.1*command[2]
            if not costmap.free(point):return False
        return True


class Autopilot:
    def __init__(self,model,data,max_speed=.35):
        self.builder=SceneCostmap(model,data);self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='autopilot-map')
        self.walk_speed=max_speed;self.run_speed=2.4;self.speed_mode=1
        self.max_speed=max_speed;self.future=None;self.pending=None;self.generation=0
        self.goal=None;self.path=[];self.follower=None;self.costmap=None;self.active=False
        self.state='idle';self.message='Автопилот готов';self.info={};self.last_refresh=-np.inf
        self.last_progress_time=None;self.progress_origin=None;self.turn_since=None;self.arrival_since=None
        self.request_id=None;self.replans=0

    def set_speed_mode(self,mode,run_speed=None):
        if mode not in (1,2):raise ValueError('Autopilot requires WALK or RUN')
        if run_speed is not None:
            if not np.isfinite(run_speed) or not 1.<=run_speed<=2.8:raise ValueError('Run speed outside tested limits')
            self.run_speed=min(float(run_speed),2.4)
        self.speed_mode=mode;self.max_speed=self.run_speed if mode==2 else self.walk_speed
        if self.follower is not None:self.follower.max_speed=self.max_speed

    def _plan(self,snapshot,start,goal,stamp,radius):
        costmap=self.builder.build(snapshot,stamp,radius)
        path,info=plan_path(costmap,start,goal)
        return costmap,path,info

    def request(self,goal,data,now,request_id=None,radius=.38):
        goal=np.asarray(goal,float)
        if goal.shape!=(2,) or not np.isfinite(goal).all():raise ValueError('Некорректная цель')
        if request_id is not None and request_id==self.request_id:return
        self.generation+=1;self.goal=goal;self.path=[];self.follower=None;self.active=True;self.replans=0
        self.radius=radius
        self.request_id=request_id;self.state='planning';self.message='Строю маршрут';self.info={}
        self.last_progress_time=None;self.turn_since=None;self.arrival_since=None
        self.pending=(self.generation,self.builder.snapshot(data),data.qpos[:2].copy(),goal.copy(),now,radius)
        if self.future is not None:self.future.cancel()
        self._submit()

    def _submit(self):
        if self.future is not None and not self.future.done():return
        if self.pending is None:return
        gen,snapshot,start,goal,stamp,radius=self.pending;self.pending=None
        self.future=self.pool.submit(self._plan,snapshot,start,goal,stamp,radius);self.future_generation=gen;self.future_kind='plan'

    def cancel(self,message='Остановлено пользователем'):
        self.active=False;self.generation+=1;self.pending=None;self.state='stopped';self.message=message
        if self.future is not None:self.future.cancel()

    def poll(self,now):
        if self.future is not None and self.future.done():
            future=self.future;self.future=None
            if self.future_generation==self.generation:
                try:
                    if self.future_kind=='plan':
                        self.costmap,self.path,self.info=future.result();self.follower=PathFollower(self.path,self.max_speed)
                        self.last_refresh=now;self.state='ready';self.message='Маршрут готов'
                        self.last_progress_time=None;self.turn_since=None
                    else:self.costmap=future.result();self.last_refresh=now
                except Exception as error:
                    self.active=False;self.state='blocked';self.message=str(error)
        self._submit()

    def command(self,data,yaw,reference_heading,now,paused=False,operator_present=True):
        self.poll(now)
        if not self.active:return np.zeros(3)
        if paused:return np.zeros(3)
        if not operator_present:self.cancel('Потеря связи с оператором');return np.zeros(3)
        up_z=1-2*float(data.qpos[4]**2+data.qpos[5]**2)
        if data.qpos[2]<.55 or up_z<np.cos(.65):self.cancel('Потеря устойчивости: остановка');return np.zeros(3)
        if self.follower is None:return np.zeros(3)
        if self.future is None and now-self.last_refresh>.5:
            self.future=self.pool.submit(self.builder.build,self.builder.snapshot(data),now,self.radius)
            self.future_generation=self.generation;self.future_kind='map'
        if now-self.last_refresh>1.5:
            self.state='waiting';self.message='Ожидание свежей карты препятствий';return np.zeros(3)
        if not self.costmap.free(data.qpos[:2]):self.cancel('Препятствие слишком близко');return np.zeros(3)
        command,state=self.follower.command(data.qpos[:2],yaw,self.costmap,reference_heading,float(np.linalg.norm(data.qvel[:2])))
        if state=='blocked':
            if self.replans>=2:self.cancel('Проход перекрыт');return np.zeros(3)
            self.replans+=1;self.generation+=1;self.state='planning';self.message='Препятствие: перестраиваю маршрут'
            self.follower=None;self.pending=(self.generation,self.builder.snapshot(data),data.qpos[:2].copy(),self.goal.copy(),now,self.radius)
            self._submit();return np.zeros(3)
        if state=='arriving':
            self.state='arriving';self.message='Останавливаюсь у цели'
            if np.linalg.norm(data.qvel[:2])<.18:
                if self.arrival_since is None:self.arrival_since=now
                if now-self.arrival_since>.6:self.active=False;self.state='arrived';self.message='Цель достигнута'
            else:self.arrival_since=None
            return command
        self.state=state;self.message='Поворачиваюсь' if state=='turning' else ('Бегу по маршруту' if self.speed_mode==2 else 'Иду по маршруту')
        if state=='turning':
            if self.turn_since is None:self.turn_since=now
            if now-self.turn_since>20:self.cancel('Не удалось завершить поворот')
            self.last_progress_time=None
        else:
            self.turn_since=None
            if self.last_progress_time is None:
                self.progress_origin=self.follower.progress;self.last_progress_time=now
            elif self.follower.progress-self.progress_origin>.2:
                self.progress_origin=self.follower.progress;self.last_progress_time=now
            elif now-self.last_progress_time>8:self.cancel('Робот не продвигается: остановка')
        return command if self.active else np.zeros(3)

    def status(self):
        return dict(enabled=True,active=self.active,state=self.state,message=self.message,
                    speed_mode=self.speed_mode,max_speed_m_s=self.max_speed,goal=None if self.goal is None else self.goal.tolist(),path=np.asarray(self.path).tolist(),
                    request_id=self.request_id,replans=self.replans,**self.info)

    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
