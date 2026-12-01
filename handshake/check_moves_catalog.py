"""Qualify every pinned G1 Moves export; never hide a reset between cycles."""
import argparse,hashlib,json,time
from pathlib import Path
import mujoco,numpy as np
from .g1_moves_npc import CATALOG,Policy,Controller,robot_spec
from .prepare_g1_moves import MANIFEST


def run(row,out,seeds=1,cycles=3):
    p=Policy(row['clip']);s=mujoco.MjSpec.from_string('<mujoco><option timestep=".004" iterations="10" ls_iterations="20" integrator="implicitfast"/><worldbody><geom type="plane" size="0 0 .05" condim="3"/></worldbody></mujoco>')
    s.attach(robot_spec(p),prefix='npc_catalog_',frame=s.worldbody.add_frame(name='actor'))
    m=s.compile();reports=[]
    for seed in range(seeds):
        d=mujoco.MjData(m)
        c=Controller(m,d,'catalog',row['clip'],(0.,0.),0.);c.p=p;c.stage_half=None;c.loop=True;c.reset()
        rng=np.random.default_rng(seed);d.qpos[c.qa]+=rng.uniform(-.001,.001,29);mujoco.mj_forward(m,d)
        positions=[];joint_errors=[];times=[];complete=False;single_ok=False
        for k in range(cycles*p.frames+1):
            begin=time.perf_counter();c.prepare(d.time)
            for _ in range(5):c.apply();mujoco.mj_step(m,d)
            times.append((time.perf_counter()-begin)*1000)
            positions.append(d.qpos[c.root_q:c.root_q+2].copy())
            joint_errors.append(float(np.mean(abs(d.qpos[c.qa]-p.q[c.frame]))))
            if k==p.frames-1:single_ok=not c.failed
            if c.failed or not np.isfinite(d.qpos).all():break
        span=np.ptp(positions,axis=0);extent=np.max(abs(np.asarray(positions)),axis=0)
        if len(positions)>=cycles*p.frames and not c.failed:complete=True
        reports.append(dict(seed=seed,seconds=float(d.time),full_clip=single_ok,cycles_ok=complete,
                    failed=c.failed,reason=c.reason,fallen=c.fallen,warnings=int(d.warning.number.sum()),
                    finite=bool(np.isfinite(d.qpos).all()),root_span_m=span.tolist(),max_abs_xy_m=extent.tolist(),
                    joint_mae_rad=float(np.mean(joint_errors)),control_physics_p95_ms=float(np.percentile(times,95))))
    result=dict(clip=row['clip'],category=row['category'],frames=p.frames,duration_s=p.frames*.02,obs_dim=p.dim,
                sha256=row['sha256'],cases=reports,
                full_clip_ok=all(r['full_clip'] and r['finite'] and not r['warnings'] for r in reports),
                loop_ok=all(r['cycles_ok'] and r['finite'] and not r['warnings'] for r in reports),
                fits_existing_stage=all(max(r['max_abs_xy_m'])<2.3 for r in reports))
    (out/(row['clip']+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('handshake_runs/moves_catalog'))
    ap.add_argument('--seeds',type=int,default=1);ap.add_argument('--cycles',type=int,default=3);ap.add_argument('--clip')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for row in CATALOG['clips']:
        if args.clip and row['clip']!=args.clip:continue
        result=run(row,args.out,args.seeds,args.cycles);results.append(result)
        print(json.dumps({k:result[k] for k in ('clip','full_clip_ok','loop_ok','fits_existing_stage')}),flush=True)
        summary=dict(dataset_revision=MANIFEST['dataset_revision'],mujoco=mujoco.__version__,dt=.004,control_dt=.02,
                     integrator='implicitfast',device='cpu',num_envs=1,seeds=args.seeds,cycles=args.cycles,
                     controller_sha256=hashlib.sha256(Path(__file__).with_name('g1_moves_npc.py').read_bytes()).hexdigest(),results=results)
        (args.out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
