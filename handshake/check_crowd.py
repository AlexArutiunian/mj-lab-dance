"""Finite single-world physical NPC check, separate from a running Quest session."""
from pathlib import Path
import argparse,json,time,hashlib
import mujoco,numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation
from .crowd import Crowd

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=35)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',type=Path,default=Path('handshake_runs/crowd'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    x=SonicTracker(inspire=True,device=a.device,scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,crowd=True,physics_dt=.004)
    x.crowd=Crowd(x,asynchronous=False);nav=Navigation(asynchronous=False);nav.enter(np.r_[x.data.qpos[:7],x.data.qpos[x.body_q]],0);nav.mode=1
    start=time.perf_counter();q=[];mpos=[];mquat=[];minimum={r['resident'].name:1e6 for r in x.crowd.walkers+x.crowd.boxing.rows};initial={r['resident'].name:x.data.qpos[r['controller'].root_q:r['controller'].root_q+2].copy() for r in x.crowd.walkers}
    try:
        for i in range(round(a.seconds/.02)):
            t=x.data.time;nav.set_command([0,0,0],t);nav.tick(np.r_[x.data.qpos[:7],x.data.qpos[x.body_q]],t,t,.02);x.step(nav,t)
            for row in x.crowd.walkers+x.crowd.boxing.rows:minimum[row['resident'].name]=min(minimum[row['resident'].name],float(x.data.qpos[(row['controller'].root_q if 'controller' in row else row['root_q'])+2]))
            if i%5==0:q.append(x.data.qpos.copy());mpos.append(x.data.mocap_pos.copy());mquat.append(x.data.mocap_quat.copy())
            if i%100==0:print(round(t,1),json.dumps(x.crowd.status()),flush=True)
        result=dict(mujoco=mujoco.__version__,device=a.device,num_envs=1,seed=11,physics_dt=.004,seconds=a.seconds,
                    wall_seconds=time.perf_counter()-start,minimum_root_z=minimum,hero_fallen=bool(x.fallen),warnings=sum(w.number for w in x.data.warning),
                    step_stages_median_ms=np.median(x.stage_timings,axis=0).tolist(),providers=x.encoder.get_providers(),policy_sha256={f:hashlib.sha256((x.bundle/f).read_bytes()).hexdigest() for f in ['model_encoder.onnx','model_decoder.onnx']},
                    source_sha256={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ['crowd.py','crowd_scene.py','crowd_layout.py','sonic_tracker.py']},
                    **x.crowd.status())
        for r in result['residents']:r['displacement_m']=float(np.linalg.norm(np.asarray(r['xy'])-initial[r['name']]))
        (a.out/'metrics.json').write_text(json.dumps(result,indent=2));np.savez_compressed(a.out/'trace.npz',qpos=q,mocap_pos=mpos,mocap_quat=mquat,dt=.1)
        print(json.dumps(result),flush=True)
        if x.fallen or result['warnings'] or min(minimum.values())<.5:raise RuntimeError('Crowd physical validation failed')
    finally:x.crowd.close();nav.close()
if __name__=='__main__':main()
