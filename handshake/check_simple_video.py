"""Live single-G1 video benchmark; leaves scene running until Ctrl+C.

Requires an installed Quest app and ADB pairing; no APK changes.
"""
import os,subprocess,time,socket,struct,json,statistics,signal,fcntl
from pathlib import Path
root=Path(__file__).resolve().parents[1];out=root/'handshake_runs/simple_video';out.mkdir(parents=True,exist_ok=True)
session_lock=open('/tmp/g1-quest-session.lock','w')
fcntl.flock(session_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for name in ['third_status.json','fpv_status.json']:(out/name).unlink(missing_ok=True)
env=os.environ.copy();env.update(MUJOCO_GL='egl',G1_PLANNER_DEVICE='cuda',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',G1_DESKTOP_PLAYERS='0')
py='/home/al/.venvs/fab-l/bin/python';video='/home/al/.venvs/instanthmr/bin/python'
Path('/tmp/g1_simple_video.json').unlink(missing_ok=True)
commands=[('world',[py,'-u','-m','handshake.physical_live','--backend','sonic','--navigation','--physics-dt','.004','--policy-device','cuda','--fpv','--render-fps','25','--fpv-fps','25','--control-port','10083','--status-file','/tmp/g1_simple_video.json']),('controls',[video,'-u','-m','handshake.quest_usb_controls'])]
children=[];files=[];sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
def launch(name,cmd):
 f=open(out/(name+'.log'),'w');files.append(f);p=subprocess.Popen(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT);children.append(p);return p
try:
 for name,cmd in commands:launch(name,cmd)
 devices=subprocess.check_output(['adb','devices'],text=True)
 serials=[line.split()[0] for line in devices.splitlines()[1:] if '\tdevice' in line]
 if not serials:raise RuntimeError('Quest not connected to ADB')
 serial=next((x for x in serials if ':' not in x),serials[0])
 subprocess.run(['adb','-s',serial,'reverse','tcp:10085','tcp:10085'],capture_output=True,timeout=10)
 subprocess.run(['adb','-s',serial,'shell','am','start','-a','android.intent.action.MAIN','-c','org.khronos.openxr.intent.category.IMMERSIVE_HMD','-n','com.oculus.xrsamples.xrbodyfaceeyesocial/.MainActivity'],capture_output=True,timeout=20)
 status=Path('/tmp/g1_simple_video.json');begin=time.monotonic()
 while not status.exists():
  if children[0].poll() is not None:raise RuntimeError('world exited')
  if time.monotonic()-begin>90:raise TimeoutError('world startup')
  time.sleep(.2)
 for name,shm,port in [('third','g1_physics_xr_rgb','10082'),('fpv','g1_world_fpv','10086')]:
  launch(name,[video,'-u','-m','handshake.send_quest_video','--host','10.42.0.119','--port',port,'--shm',shm,'--fps','25','--quality','78','--status-file',str(out/(name+'_status.json'))])
 sock.sendto(struct.pack('<4sI',b'G1NM',1),('127.0.0.1',15562))
 rows=[];begin=time.monotonic()
 while time.monotonic()-begin<30:
  # First 5 seconds warm the render/stream pipelines.
  sock.sendto(struct.pack('<4sfff',b'G1NV',.4,0,0),('127.0.0.1',15562))
  d=json.loads(status.read_text())
  if time.monotonic()-begin>=5:rows.append(d)
  if children[0].poll() is not None:raise RuntimeError('world exited')
  time.sleep(.1)
 result=dict(seconds=25,scene='one G1 + floor, Inspire hands, live third-person + FPV, no NPC/D415',physics_dt=.004,control_dt=.02,render_fps_requested=25,fpv_resolution=[1280,720],hz_median=statistics.median(r['physics_hz'] for r in rows),hz_min=min(r['physics_hz'] for r in rows),fallen=any(r['fallen'] for r in rows),rows=rows)
 for name in ['third','fpv']:
  p=out/(name+'_status.json');result[name+'_stream']=json.loads(p.read_text()) if p.exists() else None
 (out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
 print('Simple scene remains running. Ctrl+C stops it.',flush=True)
 while children[0].poll() is None:time.sleep(1)
finally:
 for p in children:p.terminate()
 for p in children:
  try:p.wait(timeout=5)
  except subprocess.TimeoutExpired:p.kill()
 for f in files:f.close()
