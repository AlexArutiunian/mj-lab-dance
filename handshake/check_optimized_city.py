"""Isolated city control benchmark. No game ports, video SHM or live resets."""
import argparse,json,os,time
from pathlib import Path
import mujoco,numpy as np


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=12);p.add_argument('--planner',choices=['cuda','remote'],default='remote');p.add_argument('--view',choices=['forward','backward'],default='forward');p.add_argument('--out',type=Path,default=Path('handshake_runs/optimization/city.json'));args=p.parse_args()
 os.environ.update(G1_ZONE_ACTIVITY='1',G1_NPC_CHAT='0',G1_PLANNER_DEVICE=args.planner,G1_MOVES_NPCS='1',G1_MICRODUCK='1',G1_HUSKY_NPC='1',G1_OMNIXTREME_NPC='0',G1_EXTRA_NPCS='1',G1_NPC_POPULATION='compact',G1_DESKTOP_PLAYERS='0')
 from .sonic_tracker import SonicTracker
 from .sonic_navigation import Navigation
 from .crowd import Crowd
 h=SonicTracker(scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,crowd=True,second_house=True,physics_dt=.004,device='cuda',inspire=True)
 h.crowd=Crowd(h,asynchronous=True);n=Navigation(h.crowd.planner,asynchronous=True);n.enter(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],0)
 from collections import defaultdict,deque
 timings=defaultdict(lambda:deque(maxlen=200))
 def instrument(owner,name,label):
  original=getattr(owner,name)
  def call(*args,**kwargs):
   tick=time.perf_counter()
   try:return original(*args,**kwargs)
   finally:timings[label].append((time.perf_counter()-tick)*1000)
  setattr(owner,name,call)
 for name in ('boxing','extra','microduck','moves','husky','omni'):
  owner=getattr(h.crowd,name,None)
  if owner is not None:instrument(owner,'prepare',name)
 instrument(h.crowd.activity,'update','zone_checks')
 for index,row in enumerate(h.crowd.walkers):instrument(row['controller'],'compute_control','sonic_patrol_'+str(index))
 samples=[];begin=time.perf_counter();measured=None;start_tick=0;direction=np.array([0.,1. if args.view=='forward' else -1.,0.])
 try:
  for i in range(round((args.seconds+3)/.02)):
   t=h.data.time;h.zone_camera_views={'fpv':(time.monotonic(),h.data.qpos[:3]+[0,0,.55],direction.copy())}
   n.set_command([0,0,0],t);n.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],t,t,.02);tick=time.perf_counter();h.step(n,t)
   if t>=3:
    if measured is None:measured=tick;start_tick=i
    samples.append((time.perf_counter()-tick)*1000)
   # Cap at 50 Hz, just like live control, without changing simulation dt.
   remaining=tick+.02-time.perf_counter()
   if remaining>0:time.sleep(remaining)
  wall=time.perf_counter()-measured
  status=h.crowd.status();actors=status['extra_residents']+status['residents']+status['boxers']
  result=dict(component_median_ms={key:float(np.median(v)) for key,v in timings.items()},planner=h.crowd.planner.device,view=args.view,video=False,pc_players=0,control_hz=(i-start_tick+1)/wall,
    tick_ms_median=float(np.median(samples)),tick_ms_p95=float(np.percentile(samples,95)),stage_median_ms=np.median(h.stage_timings,axis=0).tolist(),activity=status['activity'],
    fallen=[r.get('name') for r in actors if r.get('fallen')],failed=[r.get('name') for r in actors if r.get('failed')],hero_fallen=h.fallen,warnings=int(h.data.warning.number.sum()),nv=int(h.model.nv),awake=int(h.data.nv_awake))
  args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2));print('RESULT '+json.dumps(result),flush=True)
 finally:
  n.close();h.crowd.close()
  from .remote_planner import shared_remote
  if h.crowd.planner.device=='remote':h.crowd.planner.session.close();shared_remote.cache_clear()


if __name__=='__main__':main()
