"""Published gait mode ranges, actual SONIC tracking in one G1+floor world."""
import argparse,json,time
from pathlib import Path
import mujoco,numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation,NeuralPlanner,locomotion_mode


def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=20);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--paced',action='store_true');p.add_argument('--out',type=Path,default=Path('handshake_runs/navigation_gaits'));args=p.parse_args()
 h=SonicTracker(physics_dt=.004,device=args.device,inspire=True);planner=NeuralPlanner(device=args.device);results=[]
 for speed in [2.4,2.8]:
  q=np.r_[0,0,.78,1,0,0,0,h.default];h.reset(q);n=Navigation(planner,asynchronous=False);n.enter(q,0);n.mode=2;n.set_run_speed(2.8)
  trace=[];begin=time.perf_counter()
  try:
   for tick in range(round(args.seconds/.02)):
    if args.paced:
     remaining=begin+tick*.02-time.perf_counter()
     if remaining>0:time.sleep(remaining)
    t=h.data.time;n.set_command([speed,0,0],t);n.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],t,t,.02)
    planned,_=n.at(t);h.step(n,t)
    trace.append([h.data.time,h.data.qpos[2],planned[2],h.data.qpos[h.body_q[3]],h.data.qpos[h.body_q[9]],np.linalg.norm(h.data.qvel[:2]),locomotion_mode(np.linalg.norm(n.velocity[:2]),True)])
   x=np.array(trace);steady=x[x[:,0]>=4]
   r=dict(speed_command=speed,seconds=h.data.time,root_z_min=float(steady[:,1].min()),root_z_p05=float(np.percentile(steady[:,1],5)),reference_z_min=float(steady[:,2].min()),low_ticks=int(np.sum(steady[:,1]<.65)),speed_median=float(np.median(steady[:,5])),fallen=h.fallen,warnings=int(h.data.warning.number.sum()),finite=bool(np.isfinite(h.data.qpos).all()),wall_s=time.perf_counter()-begin)
   r['pass']=bool(not r['fallen'] and r['warnings']==0 and r['finite'] and r['root_z_min']>.65 and r['low_ticks']==0)
   print(json.dumps(r),flush=True);results.append(r)
   out=args.out;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/f'speed_{speed}.npz',trace=x,columns=['t','actual_z','reference_z','left_knee','right_knee','speed','mode'])
  finally:n.close()
 report=dict(mujoco=mujoco.__version__,physics_dt=.004,control_dt=.02,device=args.device,paced=args.paced,inspire=True,num_envs=1,planner_seed=planner.seed,cases=results)
 (out/'metrics.json').write_text(json.dumps(report,indent=2))
 if not all(r['pass'] for r in results):raise SystemExit(1)


if __name__=='__main__':main()
