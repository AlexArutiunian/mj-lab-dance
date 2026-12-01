"""Finite integrated world fixture: two browser leases, Quest hero, sports, mock local NPC brain.

Only initial test placement is configured explicitly. During the run all robots
use motor control and one mj_step owner. No API/cloud calls or hardware access.
"""
import argparse,json,threading,time
from pathlib import Path
from http.server import ThreadingHTTPServer
import mujoco,numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation
from .crowd import Crowd
from .desktop_lan import Lobby,LanServer
from .desktop_players import Players,PlayerRenderer
from .npc_world_link import BrainLink
from .npc_voice_server import App,handler_for
from .skills_server import SkillsServer


def main():
 p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=45);p.add_argument('--out',type=Path,default=Path('handshake_runs/unified_world'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 h=SonicTracker(scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',desktop_players=2,district=True,crowd=True,physics_dt=.004,device='cuda')
 h.crowd=Crowd(h);l=Lobby(2);h.players=Players(h,l)
 # Explicit initial test placement: PC1 can talk while the Quest hero is far away.
 h.players.rows[0]['home'][:2]=[-.9,10.];h.players.reset()
 from .crowd_layout import ROUTES
 ROUTES['walker_blue']=((-.9,12.),(-.9,12.))
 brain=BrainLink(port=0,world_port=h.crowd.chat.socket.getsockname()[1]);h.crowd.chat.brain_port=brain.socket.getsockname()[1]
 app=App(world=brain);voice=ThreadingHTTPServer(('127.0.0.1',0),handler_for(app));voice.expected_host='127.0.0.1:'+str(voice.server_port)
 threading.Thread(target=voice.serve_forever,daemon=True).start();brain.start(app.conversation)
 server=LanServer(l,'127.0.0.1',18771,npc_port=voice.server_port);server.start()
 skills=SkillsServer(h.crowd.moves,port=18792,omni=h.crowd.omni);skills.start()
 renderer=PlayerRenderer(h.players);h.model.geom('floor').group=0;visual=mujoco.MjData(h.model)
 nav=Navigation(h.players.planner);nav.enter(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],time.monotonic());nav.mode=1
 stop=threading.Event();lock=threading.Lock();snapshot={};cost=[];errors=[];start=time.monotonic()
 def control():
  try:
   while not stop.is_set():
    begin=time.monotonic();nav.tick(np.r_[h.data.qpos[:7],h.data.qpos[h.body_q]],h.data.time,begin,h.dt);h.step(nav,h.data.time)
    cost.append((time.monotonic()-begin)*1000)
    with lock:snapshot.update(q=h.data.qpos.copy(),v=h.data.qvel.copy(),mp=h.data.mocap_pos.copy(),mq=h.data.mocap_quat.copy(),players=h.players.status(),hz=1/((time.monotonic()-start)/h.frames))
    stop.wait(max(0,.02-(time.monotonic()-begin)))
  except BaseException as e:errors.append(repr(e));stop.set()
 worker=threading.Thread(target=control,daemon=True);worker.start()
 # This fixture prints a temporary local join URL; do not retain its token in committed logs.
 print('UNIFIED_URL=http://127.0.0.1:18771/#'+l.token,flush=True)
 try:
  while not stop.is_set() and time.monotonic()-start<a.seconds:
   with lock:state=snapshot.copy()
   if 'q' in state:
    visual.qpos[:]=state['q'];visual.qvel[:]=state['v'];visual.mocap_pos[:]=state['mp'];visual.mocap_quat[:]=state['mq']
    mujoco.mj_kinematics(h.model,visual);mujoco.mj_comPos(h.model,visual);mujoco.mj_camlight(h.model,visual);renderer.render(visual,state)
   time.sleep(.005)
 finally:
  stop.set();worker.join(timeout=15);server.close();skills.close();brain.close();voice.shutdown();voice.server_close();renderer.close();nav.close();h.players.close();h.crowd.close()
 result=dict(mujoco=mujoco.__version__,dt=.004,control_dt=.02,wall_seconds=time.monotonic()-start,sim_seconds=float(h.data.time),frames=h.frames,physics_step_ms_p50_p95=np.percentile(cost,[50,95]).tolist(),
             errors=errors,warnings=int(h.data.warning.number.sum()),finite=bool(np.isfinite(h.data.qpos).all()),hero_fallen=h.fallen,players=h.players.status(),crowd=h.crowd.status(),brain='mock-local FAQ; no API',fixture='PC1 initially2m from blue NPC; Quest hero at origin; blue NPC stands for conversation')
 (a.out/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print('RESULT='+json.dumps({k:result[k] for k in ('sim_seconds','errors','warnings','hero_fallen','physics_step_ms_p50_p95')}),flush=True)
 if errors or result['warnings'] or not result['finite'] or result['hero_fallen']:raise SystemExit(1)
if __name__=='__main__':main()
