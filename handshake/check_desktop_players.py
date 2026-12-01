"""Finite CPU rollout, independent keyboard commands, and optional EGL cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import mujoco
import numpy as np
import onnxruntime
from .desktop_lan import Lobby
from .desktop_players import Players,PlayerRenderer
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation

def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=16)
    p.add_argument('--district',action='store_true');p.add_argument('--render',action='store_true')
    p.add_argument('--out',type=Path,default=Path('handshake_runs/desktop_lan'));args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    h=SonicTracker(scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',
                   desktop_players=2,physics_dt=.004,district=args.district)
    l=Lobby(2);h.players=Players(h,l,asynchronous=False)
    leases=[l.join(l.token)[1] for _ in range(2)]
    n=Navigation(h.players.planner,asynchronous=False);n.enter(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],0);n.mode=1
    history=[];cost=[];start=time.monotonic();renderer=None
    try:
        for k in range(round(args.seconds/.02)):
            t=h.data.time;keys=[] if t<2 else ['KeyW'] if t<6 else ['KeyW','ShiftLeft'] if t<10 else []
            for i,key in enumerate(leases):
                # Player 2 remains stationary: detect ownership/cross-command errors.
                l.input(key,dict(seq=k,keys=keys if i==0 else [],yaw=np.pi/2))
            tick=time.monotonic();n.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],t,0,h.dt)
            h.step(n,t);cost.append((time.monotonic()-tick)*1000)
            history.append([h.data.time,*[h.players.pose(r)[2] for r in h.players.rows],
                            *[float(np.linalg.norm(h.data.qvel[r['controller'].root_v:r['controller'].root_v+2])) for r in h.players.rows]])
        rows=h.players.rows
        result=dict(seed=11,simulator=mujoco.__version__,onnxruntime=onnxruntime.__version__,device='cpu',num_envs=1,
                    physics_dt=.004,control_dt=.02,seconds=h.data.time,wall_seconds=time.monotonic()-start,
                    district=args.district,commands='p1 stand2s/walk4s/run4s/stop6s; p2 stand',
                    minimum_root_z=np.min(np.asarray(history)[:,1:3],axis=0).tolist(),
                    final_xy=[h.players.pose(r)[:2].tolist() for r in rows],
                    displacement_m=[float(np.linalg.norm(h.players.pose(r)[:2]-r['home'][:2])) for r in rows],
                    end_speed_m_s=np.asarray(history)[-1,3:5].tolist(),
                    physics_step_ms_p50_p95=np.percentile(cost,[50,95]).tolist(),
                    warnings=int(h.data.warning.number.sum()),finite=bool(np.isfinite(h.data.qpos).all()),
                    policies={str(path.name):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                              [h.bundle/'model_encoder.onnx',h.bundle/'model_decoder.onnx',Path.home()/'.cache/g1-policies/sonic-low-latency/planner_sonic.onnx']})
        result['passed']=bool(result['finite'] and result['warnings']==0 and min(result['minimum_root_z'])>.5)
        (args.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
        np.savetxt(args.out/'trace.csv',history,delimiter=',',header='sim_t,player1_z,player2_z,player1_speed,player2_speed')
        if args.render:
            from PIL import Image
            h.model.vis.global_.offwidth=960;h.model.vis.global_.offheight=540
            renderer=PlayerRenderer(h.players)
            h.model.geom('floor').group=0
            for i,lease in enumerate(leases):l.input(lease,dict(seq=10**6,view='third',yaw=np.pi/2))
            renderer.render(h.data,dict(hz=0),fps=1000)
            for i,s in enumerate(l.slots):(args.out/f'player{i+1}_third.jpg').write_bytes(s.jpeg)
            for i,lease in enumerate(leases):l.input(lease,dict(seq=10**6+1,view='first',yaw=np.pi/2))
            time.sleep(.005);renderer.render(h.data,dict(hz=0),fps=1000)
            for i,s in enumerate(l.slots):(args.out/f'player{i+1}_first.jpg').write_bytes(s.jpeg)
        print(json.dumps(result,indent=2),flush=True)
        if not result['passed']:raise SystemExit(1)
    finally:
        if renderer:renderer.close()
        n.close();h.players.close()

if __name__=='__main__':main()
