"""CPU qualification of the optional Microduck group; never starts the live world."""
from pathlib import Path
import argparse,json,time,hashlib
import mujoco,numpy as np
from .microduck_npc import attach,MicroduckCrowd
from .prepare_microduck import REVISION,EXPECTED


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--dt',type=float,default=.004)
    p.add_argument('--out',type=Path,default=Path('handshake_runs/microduck'));p.add_argument('--render',action='store_true')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    if args.seconds<1 or args.seeds<1 or args.dt not in (.004,.005):raise ValueError('Invalid qualification configuration')
    s=mujoco.MjSpec.from_string('<mujoco><visual><global offwidth="960" offheight="540"/></visual><worldbody><light directional="true" pos="-10 53 5" diffuse=".8 .8 .8"/><geom name="floor" type="plane" size="0 0 .1" rgba=".35 .4 .35 1"/></worldbody></mujoco>')
    attach(s);m=s.compile();m.opt.timestep=args.dt;substeps=round(.02/args.dt);cases=[]
    for seed in range(args.seeds):
        d=mujoco.MjData(m);crowd=MicroduckCrowd(m,d);rng=np.random.default_rng(seed)
        # Explicit independent episode initialization only, never during a skill.
        for c in crowd.rows:
            d.qpos[c.root_q:c.root_q+2]+=rng.uniform(-.01,.01,2)
        mujoco.mj_forward(m,d);initial=[d.xpos[c.body,:2].copy() for c in crowd.rows]
        previous=[v.copy() for v in initial];travel=np.zeros(2);height=[];touch=[];leg_touch=[];trace=[];timings=[];peak=0.
        renderer=mujoco.Renderer(m,height=540,width=960) if args.render and seed==0 else None
        options=mujoco.MjvOption();options.geomgroup[3]=0
        for i in range(round(args.seconds/.02)):
            tick=time.perf_counter();crowd.prepare(d.time)
            for _ in range(substeps):crowd.apply();mujoco.mj_step(m,d)
            timings.append((time.perf_counter()-tick)*1000)
            xy=[d.xpos[c.body,:2].copy() for c in crowd.rows]
            travel+=np.linalg.norm(np.array(xy)-previous,axis=1);previous=xy
            height.append([float(d.xpos[c.body,2]) for c in crowd.rows]);trace.append(d.qpos.copy())
            contact=False;knee_contact=False
            for k in range(d.ncon):
                b=m.geom_bodyid[d.contact[k].geom]
                own=[int(body) for body in b if m.body_rootid[body]==crowd.rows[1].body]
                if 0 in b and any(m.body(body).name.endswith(('_leg','_leg_2')) for body in own):knee_contact=True
                if crowd.rows[1].body in b and 0 in b:
                    contact=True;force=np.zeros(6);mujoco.mj_contactForce(m,d,k,force);peak=max(peak,abs(float(force[0])))
            touch.append(contact);leg_touch.append(knee_contact)
            if renderer and i in (0,450,750):
                from PIL import Image
                c=mujoco.MjvCamera();c.lookat[:]=d.xpos[crowd.rows[1].body];c.distance=.65;c.elevation=-15;c.azimuth=150
                renderer.update_scene(d,camera=c,scene_option=options)
                Image.fromarray(renderer.render()).save(args.out/f'sitstand_{i:04d}.png')
            if not np.isfinite(d.qpos).all():raise FloatingPointError('Nonfinite Microduck state')
        if renderer:renderer.close()
        heights=np.array(height);contact=np.array(touch);knees=np.array(leg_touch);times=np.arange(len(height))*.02
        cycles=[]
        for start in np.arange(0,args.seconds-17.99,18):
            seated=(times>=start+7)&(times<start+10)
            upright=(times>=start+14)&(times<start+17)
            cycles.append(dict(seated_height_m=float(np.median(heights[seated,1])),standing_height_m=float(np.median(heights[upright,1])),
                               trunk_contact_s=float(contact[seated].sum()*.02),leg_contact_s=float(knees[seated].sum()*.02)))
        result=dict(seed=seed,seconds=args.seconds,travel_m=travel.tolist(),net_xy_m=[float(np.linalg.norm(d.xpos[c.body,:2]-v)) for c,v in zip(crowd.rows,initial)],
                    residents=crowd.status(),warnings=int(d.warning.number.sum()),sitstand_cycles=cycles,trunk_peak_contact_n=peak,
                    control_and_physics_p50_ms=float(np.percentile(timings,50)),control_and_physics_p95_ms=float(np.percentile(timings,95)))
        result['pass']=bool(not result['warnings'] and not any(c.failed for c in crowd.rows) and travel[0]>args.seconds*.04 and
                            all(c['standing_height_m']-c['seated_height_m']>.025 and c['leg_contact_s']>1 for c in cycles))
        cases.append(result);np.savez_compressed(args.out/f'trace_seed{seed}.npz',time_s=times,qpos=np.array(trace),height_m=heights,trunk_contact=contact,leg_contact=knees)
        print(json.dumps(result),flush=True)
    summary=dict(revision=REVISION,mujoco=mujoco.__version__,dt=args.dt,control_dt=.02,device='cpu',num_envs=1,
                 policy_hashes={k:v['sha256'] for k,v in EXPECTED.items() if k.endswith('.onnx')},
                 controller_sha256=hashlib.sha256(Path(__file__).with_name('microduck_npc.py').read_bytes()).hexdigest(),cases=cases,
                 pass_all=all(row['pass'] for row in cases),limitation='Sitstand reproduces a kneeling squat with leg-floor support, not trunk-supported sitting. Isolated flat floor; no live Quest or complete-world performance validation. Published Space XML PD, not BAM.')
    (args.out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not summary['pass_all']:raise SystemExit('Microduck qualification FAILED; inspect metrics before enabling')
if __name__=='__main__':main()
