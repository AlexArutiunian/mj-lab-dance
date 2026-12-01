"""Physical circular-path test. No coordinates or external forces drive the robot."""
from pathlib import Path
import argparse,json,hashlib,time
import mujoco,numpy as np
from .husky_controller import model,Husky
from .prepare_husky import MANIFEST


def yaw(q):
    w,x,y,z=q
    return np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z))


def circle_command(position,board_yaw,center,radius,lookahead,direction=1):
    radial=np.asarray(position)-center;angle=np.arctan2(radial[1],radial[0])
    target=center+radius*np.array([np.cos(angle+direction*lookahead/radius),np.sin(angle+direction*lookahead/radius)])
    heading=np.arctan2(target[1]-position[1],target[0]-position[0])
    return float(np.clip((heading-board_yaw+np.pi)%(2*np.pi)-np.pi,-np.pi/4,np.pi/4)),angle


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--radius',type=float,default=5)
    p.add_argument('--lookahead',type=float,default=8);p.add_argument('--speed',type=float,default=.8);p.add_argument('--phase-rate',type=float,default=1.);p.add_argument('--seconds',type=float,default=120)
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--dt',type=float,choices=[.004,.005],default=.005)
    p.add_argument('--direction',type=int,choices=[-1,1],default=1);p.add_argument('--integrator',choices=['Euler','implicitfast'],default='Euler')
    p.add_argument('--out',type=Path,default=Path('handshake_runs/husky_circle'));args=p.parse_args()
    if args.radius<=0 or args.lookahead<=0 or args.seconds<=0 or args.seeds<1:raise ValueError('Positive circle/test parameters required')
    args.out.mkdir(exist_ok=True,parents=True);m=model(args.dt);m.opt.integrator=getattr(mujoco.mjtIntegrator,'mjINT_'+args.integrator.upper());reports=[]
    center=np.array([0.,args.direction*args.radius]);nsteps=round(args.seconds/.02)
    for seed in range(args.seeds):
        d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0);d.qpos[:2]+=np.random.default_rng(seed).uniform(-.001,.001,2);mujoco.mj_forward(m,d);c=Husky(m,d,phase_rate=args.phase_rate)
        path=[];trace=[];angles=[];errors=[];speeds=[];low=0.;fallen=False;contact_s=0.;wheel_force=0.;timings=[]
        for i in range(nsteps):
            position=d.qpos[c.bq:c.bq+2];heading=yaw(d.qpos[c.bq+3:c.bq+7])
            command,angle=circle_command(position,heading,center,args.radius,args.lookahead,args.direction)
            before=time.perf_counter();c.prepare(args.speed,command,frame_yaw=heading)
            for _ in range(round(.02/args.dt)):
                c.apply();mujoco.mj_step(m,d);pairs=m.body_rootid[m.geom_bodyid[d.contact.geom]]
                contacts=((pairs[:,0]==c.robot)&(pairs[:,1]==c.board))|((pairs[:,0]==c.board)&(pairs[:,1]==c.robot))
                contact_s+=args.dt*bool(contacts.any());wheel_force=max(wheel_force,float(np.max(abs(d.actuator_force[c.wheels]))))
            timings.append((time.perf_counter()-before)*1000)
            speeds.append(float(np.linalg.norm(d.qvel[c.bv:c.bv+2])))
            path.append(d.qpos[c.bq:c.bq+2].copy());trace.append(d.qpos.copy());angles.append(angle)
            errors.append(abs(np.linalg.norm(d.qpos[c.bq:c.bq+2]-center)-args.radius))
            low=low+.02 if d.qpos[2]<.35 else 0.;fallen|=low>=.5
            if fallen or not np.isfinite(d.qpos).all():break
        angles=np.unwrap(angles);radii=np.linalg.norm(np.array(path)-center,axis=1)
        report=dict(seed=seed,seconds=float(d.time),fallen=fallen,warnings=int(d.warning.number.sum()),laps=float(args.direction*(angles[-1]-angles[0])/(2*np.pi)),
                    mean_board_speed_m_s=float(np.mean(speeds)),radius_min_m=float(radii.min()),radius_max_m=float(radii.max()),radial_p95_m=float(np.percentile(errors,95)),radial_max_m=float(max(errors)),
                    robot_board_contact_s=contact_s,wheel_drive_force_max=wheel_force,xy_span_m=np.ptp(path,axis=0).tolist(),control_physics_p95_ms=float(np.percentile(timings,95)))
        report['pass']=bool(not fallen and not report['warnings'] and report['laps']>=2 and report['radial_p95_m']<1 and wheel_force==0)
        reports.append(report);np.savez_compressed(args.out/f'seed{seed}.npz',time_s=np.arange(1,len(path)+1)*.02,qpos=trace,xy=path,radial_error_m=errors)
        print(json.dumps(report),flush=True)
    result=dict(source_revision=MANIFEST['revision'],mujoco=mujoco.__version__,dt=args.dt,integrator=args.integrator,control_dt=.02,device='cpu',num_envs=1,
                radius=args.radius,lookahead=args.lookahead,speed_command=args.speed,phase_rate=args.phase_rate,direction=args.direction,reference_frame='Current board yaw; all history angles reexpressed in the same frame',
                controller_sha256=hashlib.sha256(Path(__file__).with_name('husky_controller.py').read_bytes()).hexdigest(),cases=reports,pass_all=all(r['pass'] for r in reports))
    (args.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['pass_all']:raise SystemExit('Circle qualification FAILED')
if __name__=='__main__':main()
