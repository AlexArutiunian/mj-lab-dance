import json,time,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np,mujoco
from handshake.sonic_tracker import SonicTracker
from handshake.sonic_navigation import Navigation,NeuralPlanner,PLANNER
h=SonicTracker(physics_dt=.004,device='cuda')
q=np.r_[0,0,.78,1,0,0,0,h.default];h.reset(q)
p=NeuralPlanner(device='cuda');other=NeuralPlanner(device='cuda');assert p.session is other.session
context=np.repeat(q[None],4,axis=0)
def generate(planner):return planner.generate(context,.4,np.array([1.,0,0]),0.,2)
a=generate(p)
with ThreadPoolExecutor(2) as pool:outs=list(pool.map(generate,[p,other]))
errors=[float(np.max(abs(a-b))) for b in outs]
n=Navigation(p,asynchronous=False);n.enter(q,0);low=10.;start=time.monotonic()
try:
 for i in range(1000):
  t=h.data.time;n.set_command([.4 if t<15 else 0,0,0],t);n.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],t,t,.02);h.step(n,t);low=min(low,float(h.data.qpos[2]))
 result=dict(seconds=h.data.time,min_root_z=low,warnings=int(h.data.warning.number.sum()),finite=bool(np.isfinite(h.data.qpos).all()),xy=h.data.qpos[:2].tolist(),parallel_error=errors,wall_s=time.monotonic()-start,mujoco=mujoco.__version__,dt=.004,control_dt=.02,num_envs=1,device='cuda',planner_sha256=hashlib.sha256(PLANNER.read_bytes()).hexdigest())
 result['pass']=bool(low>.5 and result['warnings']==0 and result['finite'] and max(errors)<1e-5)
 print(json.dumps(result),flush=True)
 if not result['pass']:raise SystemExit(1)
finally:n.close()
