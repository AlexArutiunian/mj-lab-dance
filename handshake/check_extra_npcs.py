"""Mixed physical CPU NPCs in one shared world; no rendering or CUDA."""
from pathlib import Path
import argparse,json,time
import mujoco,numpy as np
from .extra_npcs import attach,ExtraCrowd
from .scene_assets import deduplicate_meshes


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=10);p.add_argument('--stunts',action='store_true');p.add_argument('--out',type=Path,default=Path('handshake_runs/extra_npcs_cpu.json'));a=p.parse_args()
    spec=mujoco.MjSpec.from_string('<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .1"/><body name="dummy_hero" pos="100 100 1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>')
    metadata=attach(spec);optimization=deduplicate_meshes(spec);m=spec.compile();m.opt.timestep=.004;m.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    d=mujoco.MjData(m);crowd=ExtraCrowd(m,d)
    if a.stunts:
        from types import SimpleNamespace
        d.qpos[:3]=[-1,-5,.1];mujoco.mj_forward(m,d);crowd.hero=SimpleNamespace(viewer_heading=np.pi)
    minimum={r['resident'].name:np.inf for r in crowd.rows};start=time.perf_counter()
    for tick in range(round(a.seconds/.004)):
        if tick%5==0:crowd.prepare(d.time)
        crowd.apply();mujoco.mj_step(m,d)
        for row in crowd.rows:
            name=row['resident'].name;minimum[name]=min(minimum[name],float(d.qpos[row['controller'].root_q+2]))
    for row in crowd.rows:
        name=row['resident'].name
        row['fallen']=row['fallen'] or minimum[name]<(.65 if row['resident'].robot=='h1' else .16)
    assert not crowd.rows[0]['controller'].torch.cuda.is_initialized()
    result=dict(cuda_initialized=False,seconds=a.seconds,physics_dt=.004,control_dt=.02,device='cpu',mujoco=mujoco.__version__,num_envs=1,seed=0,wall_s=time.perf_counter()-start,warnings=int(d.warning.number.sum()),minimum_base_z=minimum,residents=crowd.status(),optimization=optimization,model_metadata=metadata,stunt_attempts=crowd.stunt.completed+([crowd.stunt.attempt_result()] if crowd.stunt.started is not None else []))
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    if a.stunts and (crowd.stunt.attempts!=3 or not all(r['success'] for r in result['stunt_attempts'])):raise SystemExit('Shared stunt gate failed')
    if result['warnings'] or any(row['fallen'] for row in result['residents']):raise SystemExit('Shared NPC gate failed')
if __name__=='__main__':main()
