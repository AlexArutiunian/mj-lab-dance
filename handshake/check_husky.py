"""Isolated physical HUSKY qualification. Failing braking is not a city pass."""
from pathlib import Path
import argparse,json,hashlib,time
import mujoco,numpy as np
from .husky_controller import model,Husky
from .prepare_husky import MANIFEST


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--brake',choices=['source','hold-zero','hold-current','finish-cycle'],default='source')
    p.add_argument('--out',type=Path,default=Path('handshake_runs/husky'));args=p.parse_args()
    if args.seeds<1:raise ValueError('Positive seed count required')
    args.out.mkdir(parents=True,exist_ok=True);m=model();rows=[]
    for seed in range(args.seeds):
        d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0)
        d.qpos[:2]+=np.random.default_rng(seed).uniform(-.001,.001,2);mujoco.mj_forward(m,d);c=Husky(m,d,args.brake)
        path=[];trace=[];speeds=[];commands=[];contact_s=0.;peak=0.;fall=0.;fallen=False;wheel_force=0.;penetration=0.;timings=[]
        for i in range(1500):
            t=i*.02;speed=1. if t<10 else .6 if t<20 else 0.
            heading=0. if t<10 or t>=20 else (.25 if seed%2==0 else -.25)
            start=time.perf_counter();c.prepare(speed,heading)
            for _ in range(4):
                c.apply();mujoco.mj_step(m,d);pairs=m.body_rootid[m.geom_bodyid[d.contact.geom]]
                hits=np.flatnonzero(((pairs[:,0]==c.robot)&(pairs[:,1]==c.board))|((pairs[:,0]==c.board)&(pairs[:,1]==c.robot)))
                contact_s+=.005*bool(len(hits));wheel_force=max(wheel_force,float(np.max(abs(d.actuator_force[c.wheels]))))
                for k in hits:
                    force=np.zeros(6);mujoco.mj_contactForce(m,d,int(k),force);peak=max(peak,abs(float(force[0])))
                if d.ncon and t>=1:penetration=min(penetration,float(d.contact.dist.min()))
            timings.append((time.perf_counter()-start)*1000)
            path.append(d.qpos[c.bq:c.bq+2].copy());speeds.append(float(np.linalg.norm(d.qvel[c.bv:c.bv+2])))
            trace.append(d.qpos.copy());commands.append([speed,heading,c.phase])
            fall=fall+.02 if d.qpos[2]<.35 else 0.;fallen|=fall>=.5
            if not np.isfinite(d.qpos).all():raise FloatingPointError('HUSKY nonfinite state')
        result=dict(seed=seed,seconds=float(d.time),fallen=fallen,warnings=int(d.warning.number.sum()),
                    board_travel_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),board_end_xy=path[-1].tolist(),
                    stop_speed_last2s=float(np.mean(speeds[-100:])),robot_board_contact_s=contact_s,peak_contact_n=peak,
                    wheel_drive_force_max=wheel_force,min_contact_distance_after1s=penetration,control_physics_p95_ms=float(np.percentile(timings,95)))
        result['pass']=bool(not fallen and not result['warnings'] and result['board_travel_m']>3 and contact_s>20 and result['stop_speed_last2s']<.15 and wheel_force==0)
        rows.append(result);np.savez_compressed(args.out/f'seed{seed}.npz',time_s=np.arange(1,1501)*.02,qpos=trace,commands=commands,board_speed_m_s=speeds)
        print(json.dumps(result),flush=True)
    result=dict(source_revision=MANIFEST['revision'],mujoco=mujoco.__version__,dt=.005,control_dt=.02,device='cpu',num_envs=1,
                brake_mode=args.brake,cases=rows,pass_all=all(r['pass'] for r in rows),
                controller_sha256=hashlib.sha256(Path(__file__).with_name('husky_controller.py').read_bytes()).hexdigest(),
                limitation='Not integrated into the city. Experimental phase schedules differ from upstream source mode.')
    (args.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['pass_all']:raise SystemExit('HUSKY qualification FAILED; do not activate in the city')
if __name__=='__main__':main()
