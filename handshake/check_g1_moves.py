"""CPU equivalence and cyclic qualification of selected G1 Moves controllers."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,types,time
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from .g1_moves_npc import CLIPS,Policy,robot_spec,attach,MovesCrowd
from .prepare_g1_moves import ROOT,verify,MANIFEST
from .ort_runtime import session


def upstream():
    # Downloaded source reviewed: math, policy/model/runner classes and CLI only.
    # Its default ORT thread pool is replaced with our single-thread CPU session.
    path=verify('code_run_policy.py');spec=importlib.util.spec_from_file_location('moves_reference_runner',path)
    u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
    u.ort=types.SimpleNamespace(InferenceSession=lambda path,providers:session(path,'cpu'))
    return u


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--integrator',choices=['Euler','implicitfast'],default='Euler');p.add_argument('--out',type=Path,default=Path('handshake_runs/g1_moves'));p.add_argument('--clip',choices=list(CLIPS))
    args=p.parse_args()
    if args.seconds<=0 or args.seeds<1:raise ValueError('Positive duration and seed count required')
    args.out.mkdir(parents=True,exist_ok=True);u=upstream();results=[]
    for clip in ([args.clip] if args.clip else CLIPS):
        policy=Policy(clip);up=u.Policy(verify(f'{CLIPS[clip][0]}/{clip}/policy/{clip}.onnx'))
        source=u.Runner(up,u.build_model(verify('model/xmls/g1.xml'),up))
        original=up.pos if hasattr(up,'pos') else up.ref_body_pos
        root_index=up.body_names.index('pelvis');xy=original[0,root_index,:2].tolist()
        yaw=Rotation.from_quat(up.ref_body_quat[0,root_index,[1,2,3,0]]).as_euler('xyz')[2]
        rows=(('equivalence',clip,xy,yaw),)
        s=mujoco.MjSpec.from_string('<mujoco><option timestep=".004" iterations="10" ls_iterations="20"/><worldbody><geom type="plane" size="0 0 .05" condim="3"/></worldbody></mujoco>');attach(s,rows)
        m=s.compile();m.opt.integrator=getattr(mujoco.mjtIntegrator,'mjINT_'+args.integrator.upper());d=mujoco.MjData(m);crowd=MovesCrowd(m,d,rows);c=crowd.rows[0];rng=np.random.default_rng(42)
        max_obs=0.;max_action=0.
        for sample in range(32):
            frame=int(rng.integers(0,policy.frames));source.t=frame
            q=source.d.qpos.copy();q[:3]=original[frame,root_index]+rng.uniform(-.02,.02,3)
            q[3:7]=up.ref_body_quat[frame,root_index];q[source.qadr]=up.ref_joint_pos[frame]+rng.normal(0,.01,29)
            v=rng.normal(0,.05,source.m.nv);last=rng.normal(0,.1,29)
            source.d.qpos[:]=q;source.d.qvel[:]=v;source.last_action=last.copy();mujoco.mj_forward(source.m,source.d)
            d.qpos[c.root_q:c.root_q+7]=q[:7];d.qpos[c.qa]=q[source.qadr]
            d.qvel[c.root_v:c.root_v+6]=v[:6];d.qvel[c.va]=v[source.vadr];c.last[:]=last;mujoco.mj_forward(m,d)
            a=source.observation();b=c.observation(frame);max_obs=max(max_obs,float(np.max(abs(a-b))))
            action_source=up.act(a,frame)
            action_local=policy.net.run(['actions'],{'obs':b[None],'time_step':np.array([[frame]],np.float32)})[0][0]
            max_action=max(max_action,float(np.max(abs(action_source-action_local))))
        assert max_obs<2e-5 and max_action<2e-4,(clip,max_obs,max_action)
        cases=[]
        for seed in range(args.seeds):
            d=mujoco.MjData(m);crowd=MovesCrowd(m,d,rows);c=crowd.rows[0];rng=np.random.default_rng(seed)
            # Explicit new episode perturbation, never a recovery during the run.
            d.qpos[c.qa]+=rng.uniform(-.001,.001,29);mujoco.mj_forward(m,d)
            joint_errors=[];positions=[];timings=[];trace=[];phases=[]
            for i in range(round(max(args.seconds,3*policy.frames*.02)/.02)):
                before=time.perf_counter();crowd.prepare(d.time)
                for _ in range(5):crowd.apply();mujoco.mj_step(m,d)
                timings.append((time.perf_counter()-before)*1000)
                trace.append(d.qpos.copy());phases.append(c.frame)
                positions.append(d.qpos[c.root_q:c.root_q+2].copy())
                joint_errors.append(np.mean(abs(d.qpos[c.qa]-policy.q[c.frame])))
                if c.failed or not np.isfinite(d.qpos).all():break
            case=dict(seed=seed,seconds=float(d.time),cycles=c.cycles,failed=c.failed,fallen=c.fallen,reason=c.reason,warnings=int(d.warning.number.sum()),
                      joint_mae_rad=float(np.mean(joint_errors)),xy_span_m=np.ptp(positions,axis=0).tolist(),
                      control_physics_p95_ms=float(np.percentile(timings,95)))
            np.savez_compressed(args.out/f"{clip}_seed{seed}.npz",time_s=np.arange(1,len(trace)+1)*.02,qpos=np.array(trace),reference_frame=phases,joint_names=np.array(policy.joints),qpos_addresses=c.qa)
            cases.append(case)
        result=dict(clip=clip,frames=policy.frames,obs_dim=policy.dim,source_obs_max_abs=max_obs,source_action_max_abs=max_action,cases=cases,
                    pass_all=all(not r['failed'] and not r['warnings'] and r['cycles']>=3 for r in cases))
        results.append(result);print(json.dumps(result),flush=True)
    summary=dict(mujoco=mujoco.__version__,dt=.004,integrator=args.integrator,control_dt=.02,device='cpu',num_envs=1,
                 dataset_revision=MANIFEST['dataset_revision'],mjlab_revision=MANIFEST['mjlab_revision'],
                 controller_sha256=hashlib.sha256(Path(__file__).with_name('g1_moves_npc.py').read_bytes()).hexdigest(),results=results,
                 pass_all=all(row['pass_all'] for row in results),limitation='Isolated flat floor. Privileged simulator state for 160D policy; not hardware validation or complete-world FPS.')
    (args.out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    if not summary['pass_all']:raise SystemExit('G1 Moves qualification FAILED')
if __name__=='__main__':main()
