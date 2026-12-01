"""Finite shared-data OmniXtreme rollout; reference-aware error, not pelvis fall heuristics."""
import argparse,json,time
from pathlib import Path
import mujoco,numpy as np
from .omnixtreme_npc import attach,OmniCrowd,ORIGIN
from .prepare_omnixtreme import ROOT,MANIFEST


def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=149.3);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',type=Path,default=Path('handshake_runs/omni_shared'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 s=mujoco.MjSpec.from_string('<mujoco><option timestep=".004" integrator="implicitfast"/><worldbody><geom type="plane" size="0 0 .1"/></worldbody></mujoco>');attach(s);m=s.compile();d=mujoco.MjData(m);c=OmniCrowd(m,d,a.device)
 positions=[];joint_err=[];zerr=[];timings=[];start=time.monotonic();ref=np.load(ROOT/'policy/motion.npz');perm=c.u.PERM
 for k in range(round(a.seconds/.02)):
  t=time.monotonic();c.prepare(d.time)
  for _ in range(5):c.apply();mujoco.mj_step(m,d)
  timings.append((time.monotonic()-t)*1000);positions.append(d.qpos.copy());frame=min(int(c.node.episode_length_buf.item()),len(ref['joint_pos'])-1)
  joint_err.append(float(np.mean(abs(d.qpos[c.qa]-ref['joint_pos'][frame,perm]))));zerr.append(abs(float(d.qpos[c.rq+2]-ref['body_pos_w'][frame,0,2])))
  if c.failed or not np.isfinite(d.qpos).all():break
 result=dict(c.status()[0],seconds=float(d.time),wall_seconds=time.monotonic()-start,mujoco=mujoco.__version__,dt=.004,control_dt=.02,integrator='implicitfast',num_envs=1,seed=11,
             source_revision=MANIFEST['revision'],warnings=int(d.warning.number.sum()),finite=bool(np.isfinite(d.qpos).all()),joint_mae_rad=float(np.mean(joint_err)),joint_p95_rad=float(np.percentile(joint_err,95)),
             reference_root_z_error_p95_m=float(np.percentile(zerr,95)),root_xy_span_m=np.ptp(np.asarray(positions)[:,c.rq:c.rq+2],axis=0).tolist(),control_physics_p95_ms=float(np.percentile(timings,95)))
 result['pass']=bool(not c.failed and result['finite'] and result['warnings']==0 and result['joint_mae_rad']<.15 and result['reference_root_z_error_p95_m']<.15 and d.time>=a.seconds-.03)
 np.savez_compressed(a.out/'trace.npz',qpos=positions,time_s=np.arange(1,len(positions)+1)*.02,joint_error=joint_err,z_error=zerr)
 (a.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
 if not result['pass']:raise SystemExit(1)
if __name__=='__main__':main()
