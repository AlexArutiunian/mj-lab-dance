"""Controlled scene-cost ladder. Each row is a separately constructed world.

python -m handshake.check_world_stages --window 15
Quest app must already be installed/running at --host. No APK modifications.
Worker-only filters change scene composition, never live physics or policy rate.
"""
import argparse,json,os,signal,socket,statistics,struct,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCENE=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml'


def stages():
    rows=[]
    def add(name,**changes):
        previous=rows[-1].copy() if rows else dict(scene='floor',roles='',extra=False,micro=False,moves=False,husky=False,players=0)
        previous.update(changes,name=name);rows.append(previous)
    add('01_floor')
    add('02_house',scene='house')
    add('03_city',scene='city')
    add('04_walkers',roles='walk,run,box,idle')
    add('05_boxers',roles='walk,run,box,idle,spar')
    add('06_extra',extra=True)
    add('07_microduck',micro=True)
    add('08_moves',moves=True)
    add('09_husky',husky=True)
    add('10_pc1',players=1)
    add('11_pc2',players=2)
    return rows


def worker(config):
    from . import crowd_layout
    original=crowd_layout.selected_residents;roles=set(config['roles'].split(','))
    # Diagnostic-only composition filter, installed before scene/controller imports.
    crowd_layout.selected_residents=lambda:tuple(r for r in original() if r.role in roles)
    from .crowd_boxing import Boxing
    prepare=Boxing.prepare
    Boxing.prepare=lambda self,t:prepare(self,t) if self.rows else None
    if config['players']:
        from .desktop_lan import Lobby
        lobby_init=Lobby.__init__
        def occupied(self,*args,**kwargs):
            lobby_init(self,*args,**kwargs)
            leases=[]
            for i in range(len(self.slots)):
                _,lease=self.join(self.token)
                self.input(lease,dict(seq=0,keys=[],yaw=1.57079632679,pitch=0,view='first'))
                leases.append(lease)
            # Match browser input cadence so views()/connected remain active.
            import threading
            def heartbeat():
                seq=1
                while not self.closed:
                    for lease in leases:self.input(lease,dict(seq=seq,keys=[],yaw=1.57079632679,pitch=0,view='first'))
                    seq+=1;time.sleep(.075)
            threading.Thread(target=heartbeat,daemon=True,name='bench-input').start()
        Lobby.__init__=occupied
    from .sonic_tracker import SonicTracker
    tracker_init=SonicTracker.__init__
    def annotated(self,*args,**kwargs):
        tracker_init(self,*args,**kwargs)
        print('BENCH_MODEL '+json.dumps(dict(nbody=self.model.nbody,ngeom=self.model.ngeom,nv=self.model.nv,nu=self.model.nu,mujoco=__import__('mujoco').__version__)),flush=True)
    SonicTracker.__init__=annotated
    import runpy
    sys.argv=['physical_live',*sys.argv[sys.argv.index('--')+1:]]
    runpy.run_module('handshake.physical_live',run_name='__main__')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window',type=float,default=15)
    parser.add_argument('--planner',choices=['cuda','remote'],default='cuda')
    parser.add_argument('--physics-dt',type=float,choices=[.004,.005],default=.004)
    parser.add_argument('--warmup',type=float,default=5)
    parser.add_argument('--host',default='10.42.0.119')
    parser.add_argument('--spawn',type=float,nargs=3,default=[0.,-4.,1.57079632679])
    parser.add_argument('--only',default='',help='Comma separated stage numbers, e.g. 3,8,11')
    parser.add_argument('--zones',action='store_true',help='Enable validated venue activity, baseline default is off')
    parser.add_argument('--worker',help=argparse.SUPPRESS)
    args,_=parser.parse_known_args()
    if args.worker:worker(json.loads(args.worker));return
    import fcntl
    lock=open('/tmp/g1-quest-session.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.window<5:raise ValueError('Measurement window must be >=5s')
    out=ROOT/'handshake_runs/world_stages'/time.strftime('%Y%m%d-%H%M%S');out.mkdir(parents=True)
    env=os.environ.copy();env.update(MUJOCO_GL='egl',G1_PLANNER_DEVICE=args.planner,G1_NPC_CHAT='0',G1_SONIC_CUDA_GRAPH='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    selected=stages()
    if args.only:
        wanted={int(x) for x in args.only.split(',')};selected=[r for i,r in enumerate(selected,1) if i in wanted]
    if not selected:raise ValueError('No stages selected')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (out/'manifest.json').write_text(json.dumps(dict(stages=selected,window=args.window,warmup=args.warmup,host=args.host,
        physics_dt=args.physics_dt,control_dt=.02,device='cuda',planner_device=args.planner,planner_random_seed=int(os.environ.get('G1_PLANNER_SEED','1234')),
        spawn=args.spawn,simulation_distance_m=float(os.environ.get('G1_NPC_SIM_DISTANCE','0')),quest_streams=2,stream_resolution=[1280,720],stream_fps=25,jpeg_quality=78,
        desktop_clients='synthetic leases, independent server-rendered FPV; no browser decoding',
        npc_chat=False,pose_capture=False,zone_activity=args.zones,git_revision=revision),indent=2))
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);streams=[];world=None;files=[];results=[]
    video='/home/al/.venvs/instanthmr/bin/python'
    def launch(name,cmd,child_env):
        f=open(out/(name+'.log'),'w');files.append(f)
        return subprocess.Popen(cmd,cwd=ROOT,env=child_env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    def stop(p):
        if p is None or p.poll() is not None:return
        os.killpg(p.pid,signal.SIGINT)
        try:p.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    try:
        for config in selected:
            name=config['name'];print('START '+name,flush=True)
            stage_env=env.copy();stage_env.update(G1_ZONE_ACTIVITY='1' if args.zones else '0',G1_EXTRA_NPCS=str(int(config['extra'])),G1_MICRODUCK=str(int(config['micro'])),G1_MOVES_NPCS=str(int(config['moves'])),G1_HUSKY_NPC=str(int(config['husky'])),G1_OMNIXTREME_NPC='0',G1_NPC_POPULATION='compact',G1_DESKTOP_PLAYERS=str(config['players']))
            status=out/(name+'_state.json')
            cmd=[sys.executable,'-u','-m','handshake.check_world_stages','--worker',json.dumps(config),'--','--backend','sonic','--navigation','--physics-dt',str(args.physics_dt),'--policy-device','cuda','--fpv','--render-fps','25','--fpv-fps','25','--spawn',*map(str,args.spawn),'--control-port','15563','--status-file',str(status)]
            if config['scene']!='floor':cmd+=['--scene',str(SCENE)]
            if config['scene']=='city':cmd+=['--district','--second-house']
            if config['roles']:cmd+=['--crowd']
            world=launch(name,cmd,stage_env);loading=time.monotonic()
            while not status.exists():
                if world.poll() is not None:raise RuntimeError(name+' failed; see stage log')
                if time.monotonic()-loading>180:raise TimeoutError(name+' startup')
                time.sleep(.2)
            # Same two native Quest transport channels for every scene.
            if not streams:
                for label,shm,port in [('third','g1_physics_xr_rgb',10082),('fpv','g1_world_fpv',10086)]:
                    streams.append(launch(label,['bash','-c','trap "exit" INT TERM; while true; do "$@"; sleep 1; done','stage-video',video,'-u','-m','handshake.send_quest_video','--host',args.host,'--port',str(port),'--shm',shm,'--fps','25','--quality','78','--status-file',str(out/(label+'_stream.json'))],env))
            sock.sendto(struct.pack('<4sI',b'G1NM',1),('127.0.0.1',15562))
            rows=[];begin=time.monotonic();last_stamp=None
            while time.monotonic()-begin<args.warmup+args.window:
                sock.sendto(struct.pack('<4sfff',b'G1NV',.4,0,0),('127.0.0.1',15562))
                if world.poll() is not None:raise RuntimeError(name+' exited')
                if any(p.poll() is not None for p in streams):raise RuntimeError('Quest stream stopped')
                try:d=json.loads(status.read_text())
                except json.JSONDecodeError:time.sleep(.02);continue
                if time.monotonic()-begin>=args.warmup and d['timestamp']!=last_stamp:
                    rows.append(d);last_stamp=d['timestamp']
                time.sleep(.05)
            first,last=rows[0],rows[-1]
            wall=last['timestamp']-first['timestamp']
            rate=(last['frames']-first['frames'])/wall
            timings=[r['step_stages_median_ms'] for r in rows if r.get('step_stages_median_ms')]
            crowd=last.get('crowd') or {}
            actors=crowd.get('extra_residents',[])+crowd.get('residents',[])+crowd.get('boxers',[])+(last.get('players') or [])
            result=dict(config=config,control_hz=rate,rtf=rate*.02,hz_median=statistics.median(r['physics_hz'] for r in rows),stage_median_ms=[statistics.median(x[i] for x in timings) for i in range(3)],hero_fallen=any(r['fallen'] for r in rows),fallen_actors=[a.get('name',a.get('player')) for a in actors if a.get('fallen')],seconds_measured=wall,frames=last['frames']-first['frames'],pose_xy=last.get('pose_xy'),streams={})
            for label in ['third','fpv']:
                sp=out/(label+'_stream.json')
                result['streams'][label]=json.loads(sp.read_text()) if sp.exists() else None
            log=(out/(name+'.log')).read_text()
            line=next((x for x in log.splitlines() if x.startswith('BENCH_MODEL ')),None)
            result['model']=json.loads(line[len('BENCH_MODEL '):]) if line else None
            result['warnings_in_log']=[x for x in log.splitlines() if any(word in x for word in ['Nan, Inf','WARNING:','QACC','contact buffer'])]
            results.append(result);(out/'results.json').write_text(json.dumps(results,indent=2));(out/(name+'_samples.json')).write_text(json.dumps(rows))
            print('RESULT '+json.dumps(result),flush=True)
            stop(world);world=None
        print('DONE '+str(out),flush=True)
    finally:
        stop(world)
        for p in streams:stop(p)
        for f in files:f.close()
        sock.close()


if __name__=='__main__':main()
