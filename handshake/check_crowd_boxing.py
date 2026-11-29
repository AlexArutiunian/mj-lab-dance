"""Compare arena separations using real PPO actors and MuJoCo contacts."""
from dataclasses import replace
from pathlib import Path
import argparse,json,time
import mujoco,numpy as np
from .crowd_scene import add_residents
from .crowd_layout import RESIDENTS
from .crowd_boxing import Boxing

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=55);p.add_argument('--separations',type=float,nargs='+',default=[.95,1.05,1.15]);p.add_argument('--out',type=Path,default=Path('handshake_runs/crowd/boxing_check'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for sep in a.separations:
        residents=[replace(r,xy=(-15.,-12.+(-sep/2 if r.name=='boxer_red' else sep/2))) for r in RESIDENTS if r.role=='spar']
        spec=mujoco.MjSpec();spec.option.timestep=.004;spec.option.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,.1]);add_residents(spec,residents)
        m=spec.compile();d=mujoco.MjData(m);b=Boxing(m,d,residents);minimum=[1.,1.];trace=[];start=time.perf_counter();fallen=False
        initial_min=min((c.dist for c in d.contact if set(m.body_rootid[m.geom_bodyid[c.geom]])==set(r['pelvis'] for r in b.rows)),default=0.)
        for i in range(round(a.seconds/.02)):
            b.prepare(d.time)
            for _ in range(5):b.apply();mujoco.mj_step(m,d);b.contacts()
            trace.append(d.qpos.copy())
            for j,row in enumerate(b.rows):minimum[j]=min(minimum[j],float(d.qpos[row['root_q']+2]))
            if min(minimum)<.5:fallen=True;break
        result=dict(separation_m=sep,seconds=float(d.time),wall_s=time.perf_counter()-start,min_root_z=minimum,fallen=fallen,contact_substeps=b.contact_steps,peak_normal_force_n=b.peak_contact_n,initial_interpenetration_m=initial_min,warnings=sum(w.number for w in d.warning))
        results.append(result);np.savez_compressed(a.out/(str(sep)+'_trace.npz'),qpos=trace,dt=.02);print(json.dumps(result),flush=True)
    (a.out/'metrics.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
