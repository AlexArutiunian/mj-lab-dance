"""CPU isolated full-city zone transitions; never binds game ports or video SHM."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation
from .crowd import Crowd
from .desktop_players import Players
from .desktop_lan import Lobby


def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=14);args=p.parse_args()
 os.environ.update(G1_ZONE_ACTIVITY='1',G1_NPC_CHAT='0',G1_PLANNER_DEVICE='cpu',G1_MOVES_NPCS='1',G1_MICRODUCK='1',G1_HUSKY_NPC='1',G1_OMNIXTREME_NPC='0',G1_EXTRA_NPCS='1',G1_NPC_POPULATION='compact')
 h=SonicTracker(scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,crowd=True,second_house=True,desktop_players=1,physics_dt=.004,device='cpu',inspire=True)
 h.crowd=Crowd(h,asynchronous=False);lobby=Lobby(1);h.players=Players(h,lobby,asynchronous=False)
 n=Navigation(h.crowd.planner,asynchronous=False);n.enter(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],0)
 a=h.crowd.activity;normal_observers=a.observers;phase='far';samples=[];paused_dof_min=h.model.nv;begin=time.perf_counter()
 try:
  for i in range(round(args.seconds/.02)):
   t=h.data.time
   if 5<=t<8:
    a.observers=lambda:normal_observers()+[(np.array([-18.,20.,1.4]),h.model.body('pelvis').id)]
    phase='second_camera_near_dance'
   elif 8<=t<11:
    a.observers=lambda:normal_observers()+[(np.array([16.,60.,1.4]),h.model.body('pelvis').id)]
    phase='second_camera_near_skate'
   else:a.observers=normal_observers;phase='far'
   n.set_command([0,0,0],t);n.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],t,t,.02);h.step(n,t)
   paused_dof_min=min(paused_dof_min,h.data.nv_awake)
   if i%50==0:
    row=dict(sim_time=h.data.time,phase=phase,activity=a.status(),awake_dofs=int(h.data.nv_awake),hero_fallen=h.fallen)
    samples.append(row);print(json.dumps(row),flush=True)
  status=h.crowd.status();actors=status['extra_residents']+status['residents']+status['boxers']+h.players.status()
  result=dict(seconds=h.data.time,planner_seed=n.planner.seed,device='cpu',num_envs=1,nv=int(h.model.nv),min_awake_dofs=int(paused_dof_min),activity=a.status(),fallen=[r.get('name',r.get('player')) for r in actors if r.get('fallen')],failed=[r.get('name') for r in actors if r.get('failed')],hero_fallen=h.fallen,warnings=int(h.data.warning.number.sum()),wall_s=time.perf_counter()-begin,samples=samples)
  dance=a.zones['dance_studio']
  result['pass']=bool(dance.pauses>=1 and dance.wakes>=1 and paused_dof_min<h.model.nv-100 and a.error is None and not result['fallen'] and not result['failed'] and not h.fallen and result['warnings']==0)
  out=Path('handshake_runs/zone_city');out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(result,indent=2));print('RESULT '+json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
  if not result['pass']:raise SystemExit(1)
 finally:n.close();h.players.close();h.crowd.close()


if __name__=='__main__':main()
