"""Finite real control-loop checks on isolated localhost ports, no Quest traffic."""
import time,json,socket,struct,threading
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from .sonic_tracker import SonicTracker
from .sonic_navigation import Navigation
from .physical_live import control_loop
from .autopilot_protocol import goal_packet,stop_packet
import argparse
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=Path('handshake_runs/autopilot/loop'));parser.add_argument('--port',type=int,default=15582);options=parser.parse_args()
out=options.out;out.mkdir(parents=True,exist_ok=True);status=out/'loop_status.json'
t=SonicTracker(inspire=True,device='cpu',scene=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml',district=True,physics_dt=.004)
q=np.r_[0,0,.78,1,0,0,0,t.default];t.reset(q);n=Navigation();n.enter(q,time.monotonic());n.mode=1
sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.bind(('127.0.0.1',options.port));sock.setblocking(False);client=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
args=SimpleNamespace(delay=.25,start_paused=True,navigation_upper_body=False,autopilot=True,district=True,backend='sonic',policy_device='cpu',status_file=str(status))
stop=threading.Event();lock=threading.Lock();snap={};thread=threading.Thread(target=control_loop,args=(t,args,sock,snap,lock,stop,n),daemon=True);thread.start();metrics={}
def send(packet):client.sendto(packet,('127.0.0.1',options.port))
def read():
 try:return json.loads(status.read_text())
 except (OSError,ValueError):return {}
def wait(test,seconds=15,paused=0,heartbeat=True):
 end=time.monotonic()+seconds
 while time.monotonic()<end:
  if heartbeat:send(struct.pack('<4sI',b'G1PA',paused))
  s=read()
  if test(s):return s
  if 'error' in snap:raise RuntimeError(snap['error'])
  time.sleep(.1)
 raise RuntimeError('Timeout: '+json.dumps(read()))
try:
 wait(lambda s:s.get('autopilot',{}).get('enabled'),paused=1)
 send(struct.pack('<4sI',b'G1NM',0));wait(lambda s:s.get('navigation_mode')==0,paused=1)
 send(struct.pack('<4sI',b'G1NM',1));wait(lambda s:s.get('navigation_mode')==1,paused=1)
 send(goal_packet(1.6,0));s=wait(lambda s:s.get('autopilot',{}).get('state')=='ready',paused=1);metrics['planned_while_paused']=s['pose_xy'];print('planned',s['autopilot'],flush=True)
 s=wait(lambda s:s.get('autopilot',{}).get('state') in ('arrived','blocked','stopped'),seconds=35)
 assert s['autopilot']['state']=='arrived',s
 metrics['arrival']=dict(xy=s['pose_xy'],error=float(np.linalg.norm(np.array(s['pose_xy'])-[1.6,0])),fallen=s['fallen']);print('arrival',metrics['arrival'],flush=True)
 send(goal_packet(1.6,2));wait(lambda s:s.get('autopilot',{}).get('active'))
 send(struct.pack('<4sfff',b'G1NV',0,0,.2));s=wait(lambda s:s.get('autopilot',{}).get('message')=='Ручное управление стиком')
 metrics['manual_override']=s['autopilot'];print('override',s['autopilot']['state'],flush=True)
 send(struct.pack('<4sfff',b'G1NV',0,0,0));send(goal_packet(1.6,2));wait(lambda s:s.get('autopilot',{}).get('active'))
 s=wait(lambda s:s.get('autopilot',{}).get('message')=='Потеря связи с оператором',seconds=5,heartbeat=False);metrics['operator_loss']=s['autopilot'];print('operator loss ok',flush=True)
 send(goal_packet(-15.7,3.4));s=wait(lambda s:s.get('autopilot',{}).get('state')=='blocked');metrics['closed_door']=s['autopilot'];print('closed door',s['autopilot']['message'],flush=True)
 metrics['fallen']=s['fallen'];assert not s['fallen'];metrics['passed']=True
finally:
 stop.set();thread.join(10);n.close();sock.close();client.close();(out/'loop_metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False));print('RESULT',json.dumps(metrics,ensure_ascii=False),flush=True)
