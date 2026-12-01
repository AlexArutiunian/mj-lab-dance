"""Unoccupied avatars keep 50Hz SONIC but do not infer locomotion plans."""
import argparse,json,time
from pathlib import Path
import mujoco,numpy as np
from .sonic_tracker import SonicTracker
from .desktop_lan import Lobby
from .desktop_players import Players
from .sonic_navigation import Navigation

def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=60);p.add_argument('--seeds',type=int,default=3);a=p.parse_args()
 h=SonicTracker(scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',desktop_players=2,physics_dt=.004,device='cuda')
 lobby=Lobby(2);h.players=Players(h,lobby,asynchronous=False);n=Navigation(h.players.planner,asynchronous=False);rows=[]
 try:
  for seed in range(a.seeds):
   h.reset(np.r_[0,0,.78,1,0,0,0,h.default]);rng=np.random.default_rng(seed)
   for r in h.players.rows:h.data.qpos[r['controller'].body_q]+=rng.uniform(-.001,.001,29)
   mujoco.mj_forward(h.model,h.data);n.enter(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],0)
   low=np.ones(2)*10;begin=time.monotonic()
   for _ in range(round(a.seconds/.02)):
    h.step(n,h.data.time);low=np.minimum(low,[h.players.pose(r)[2] for r in h.players.rows])
   result=dict(seed=seed,seconds=h.data.time,min_root_z=low.tolist(),root_drift_m=[float(np.linalg.norm(h.players.pose(r)[:2]-r['home'][:2])) for r in h.players.rows],planner_calls=[r['nav'].calls for r in h.players.rows],warnings=int(h.data.warning.number.sum()),wall_seconds=time.monotonic()-begin)
   result['pass']=bool(min(low)>.5 and not result['warnings'] and max(result['root_drift_m'])<.5 and result['planner_calls']==[0,0]);rows.append(result);print(json.dumps(result),flush=True)
  out=Path('handshake_runs/desktop_idle');out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(dict(mujoco=mujoco.__version__,dt=.004,control_dt=.02,device='cuda',num_envs=1,cases=rows),indent=2)+'\n')
  if not all(r['pass'] for r in rows):raise SystemExit(1)
 finally:h.players.close();n.close()
if __name__=='__main__':main()
