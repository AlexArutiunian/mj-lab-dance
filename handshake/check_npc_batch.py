"""CPU batch equivalence and actor timing, with separate per-robot histories."""
from pathlib import Path
import argparse,hashlib,json,time
import mujoco,numpy as np
from .npc_policies import isolated_model,CpuPolicy,prepare_batch
from .prepare_npc_policies import ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('handshake_runs/npc_batch_cpu.json'))
    args=parser.parse_args();rows=[];rng=np.random.default_rng(20261130)
    for kind in ('go2','lite3','h1','go2_him','b2','go2w'):
        model=isolated_model(kind,.004)
        scalar=[CpuPolicy(kind,model,mujoco.MjData(model)) for _ in range(2)]
        grouped=[CpuPolicy(kind,model,mujoco.MjData(model)) for _ in range(2)]
        if kind=='h1':assert len({id(c.actor) for c in scalar+grouped})==4
        else:assert all(c.actor is scalar[0].actor for c in scalar+grouped)
        maximum=0.
        for tick in range(30):
            commands=[]
            for reference,candidate in zip(scalar,grouped):
                reference.data.qpos[reference.qa]=reference.default+rng.normal(0,.025,len(reference.qa))
                reference.data.qvel[reference.va]=rng.normal(0,.1,len(reference.va))
                candidate.data.qpos[:]=reference.data.qpos;candidate.data.qvel[:]=reference.data.qvel
                mujoco.mj_forward(model,reference.data);mujoco.mj_forward(model,candidate.data)
                command=rng.uniform([.05,-.05,-.2],[.4,.05,.2]);commands.append(command)
                reference.prepare(tick*.02,command)
            prepare_batch(list(zip(grouped,commands)),tick*.02)
            for reference,candidate in zip(scalar,grouped):
                maximum=max(maximum,float(np.max(np.abs(reference.last-candidate.last))))
                np.testing.assert_allclose(candidate.last,reference.last,atol=5e-6,rtol=1e-5)
                reference.apply();candidate.apply()
                np.testing.assert_allclose(candidate.data.ctrl,reference.data.ctrl,atol=.002,rtol=1e-4)
        assert not np.shares_memory(grouped[0].last,grouped[1].last)
        if grouped[0].history:assert not np.shares_memory(grouped[0].history[0],grouped[1].history[0])
        controller=scalar[0];torch=controller.torch
        if kind=='h1':
            for c in scalar+grouped:
                c.reset();assert not c.actor.hidden_state.count_nonzero();assert not c.actor.cell_state.count_nonzero()
            row=dict(robot=kind,max_action_error=maximum,separate_histories=True,shared_actor=False,recurrent_reset_verified=True,policy_sha256=hashlib.sha256((ROOT/kind/'policy.pt').read_bytes()).hexdigest())
            rows.append(row);print(json.dumps(row),flush=True);continue
        # Benchmark four actors to expose fixed inference overhead, not whole physics.
        inputs=torch.from_numpy(rng.normal(0,.05,(4,len(controller.observation(0.)))).astype(np.float32))
        timing=[[],[]]
        with torch.inference_mode():
            for tick in range(220):
                for mode in (tick%2,1-tick%2):
                    start=time.perf_counter()
                    if mode:controller.actor(inputs)
                    else:
                        for i in range(4):controller.actor(inputs[i:i+1])
                    if tick>=20:timing[mode].append((time.perf_counter()-start)*1000)
        assert not torch.cuda.is_initialized()
        row=dict(robot=kind,max_action_error=maximum,separate_histories=True,shared_actor=True,
                 scalar_four_median_ms=float(np.median(timing[0])),batch_four_median_ms=float(np.median(timing[1])),
                 policy_sha256=hashlib.sha256((ROOT/kind/'policy.pt').read_bytes()).hexdigest())
        rows.append(row);print(json.dumps(row),flush=True)
    result=dict(device='cpu',cuda_initialized=False,mujoco=mujoco.__version__,num_envs=1,
                seed=20261130,physics_dt=.004,control_dt=.02,rows=rows)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
