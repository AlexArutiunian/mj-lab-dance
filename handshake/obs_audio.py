"""Quest microphone and playback -> private PulseAudio buses -> OBS, no files."""
import argparse,json,os,signal,subprocess,threading,time
from collections import deque
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CONFIG=Path.home()/'.local/state/g1-stream/audio.json'
STATUS=CONFIG.with_name('audio_status.json')
SCRCPY=Path.home()/'.cache/g1-stream/scrcpy/scrcpy-linux-x86_64-v5.0.1/scrcpy'
INPUTS={'mic':('Quest / твой голос','g1_quest_mic'),'npc':('Quest / голоса NPC','g1_quest_npc')}


def enabled():
    try:return bool(json.loads(CONFIG.read_text()).get('enabled'))
    except (OSError,ValueError):return False


def pulse(command):return subprocess.check_output(['pactl',*command],text=True,stderr=subprocess.PIPE,timeout=4)


def ensure_sinks():
    names={d['name'] for d in json.loads(pulse(['-f','json','list','sinks']))}
    for label,(_,name) in INPUTS.items():
        if name not in names:pulse(['load-module','module-null-sink','sink_name='+name,'rate=48000','channels=2','sink_properties=device.description=Quest_'+label+'_OBS'])


def initial_filters(obs,title,microphone=False):
    definitions=[]
    if microphone:
        definitions += [('Усиление Quest','gain_filter',{'db':18.}),
                        ('Ровный голос','compressor_filter',{'ratio':3.,'threshold':-18.,'attack_time':8,'release_time':100,'output_gain':4.})]
    definitions.append(('Защита от перегруза','limiter_filter',{'threshold':-3.,'release_time':60}))
    existing={f['filterName'] for f in obs.call('GetSourceFilterList',sourceName=title)['filters']}
    for index,(name,kind,settings) in enumerate(definitions):
        if name not in existing:obs.call('CreateSourceFilter',sourceName=title,filterName=name,filterKind=kind,filterSettings=settings)
        obs.call('SetSourceFilterIndex',sourceName=title,filterName=name,filterIndex=index)


def configure_obs():
    from .obs_control import Obs
    obs=Obs()
    try:
        if obs.call('GetSceneCollectionList').get('currentSceneCollectionName')!='G1 Live':raise RuntimeError('Select the G1 Live scene collection in OBS')
        scenes=[s['sceneName'] for s in obs.call('GetSceneList')['scenes']]
        inputs={i['inputName'] for i in obs.call('GetInputList')['inputs']}
        for title,sink in INPUTS.values():
            fresh=title not in inputs
            if fresh:
                obs.call('CreateInput',sceneName=scenes[0],inputName=title,inputKind='pulse_input_capture',inputSettings={'device_id':sink+'.monitor'},sceneItemEnabled=True)
            obs.call('SetInputSettings',inputName=title,inputSettings={'device_id':sink+'.monitor'},overlay=True)
            if fresh:
                obs.call('SetInputMute',inputName=title,inputMuted=False)
                obs.call('SetInputVolume',inputName=title,inputVolumeDb=-3.)
                obs.call('SetInputAudioMonitorType',inputName=title,monitorType='OBS_MONITORING_TYPE_NONE')
                obs.call('SetInputAudioTracks',inputName=title,inputAudioTracks={str(i):i==1 for i in range(1,7)})
                initial_filters(obs,title,microphone=sink=='g1_quest_mic')
            for scene in scenes:
                existing=obs.call('GetSceneItemList',sceneName=scene)['sceneItems']
                if not any(item['sourceName']==title for item in existing):obs.call('CreateSceneItem',sceneName=scene,sourceName=title,sceneItemEnabled=True)
        # Never calls StartStream/StartRecord. The caller controls broadcasting.
        return obs.call('GetStreamStatus')['outputActive']
    finally:obs.close()


def serial():
    try:result=subprocess.run(['adb','devices'],capture_output=True,text=True,timeout=4)
    except subprocess.TimeoutExpired:return None
    devices=[line.split()[0] for line in result.stdout.splitlines()[1:] if '\tdevice' in line]
    return next((d for d in devices if ':' not in d),None) or next((d for d in devices if ':' in d),None)


def capture(label,device,log):
    command=[str(SCRCPY),'--serial='+device,'--no-video','--no-control','--no-window','--require-audio','--audio-buffer=100',
             '--audio-source='+('playback' if label=='npc' else 'mic-voice-communication')]
    if label=='npc':command.append('--audio-dup')
    env=os.environ.copy();env.update(SDL_AUDIO_DRIVER='pulseaudio',SDL_AUDIODRIVER='pulseaudio',PULSE_SINK=INPUTS[label][1])
    child=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    def read():
        for line in child.stdout:log.append(line.strip())
    threading.Thread(target=read,daemon=True,name='quest-'+label+'-log').start()
    return child


def route(children):
    # Pulse stream-restore may override SDL's requested default device. Select
    # the exact child PID; never move unrelated desktop audio or default sinks.
    try:
        inputs=json.loads(pulse(['-f','json','list','sink-inputs']))
        sinks={d['name']:d['index'] for d in json.loads(pulse(['-f','json','list','sinks']))}
    except (subprocess.SubprocessError,OSError,ValueError):return {}
    routed={}
    for label,child in children.items():
        target=INPUTS[label][1]
        if target not in sinks:continue
        for row in inputs:
            if row.get('properties',{}).get('application.process.id')!=str(child.pid):continue
            if row['sink']!=sinks[target]:
                try:pulse(['move-sink-input',str(row['index']),target])
                except (subprocess.SubprocessError,OSError):
                    # USB loss / SDL reconnect can remove this stream after the
                    # list call. Retry the new stream next tick, keep capture alive.
                    continue
            routed[label]=row['index']
    return routed


def stop(children):
    for child in children.values():
        if child.poll() is None:child.terminate()
    for child in children.values():
        try:child.wait(timeout=3)
        except subprocess.TimeoutExpired:child.kill();child.wait()


def run():
    import websocket
    if not SCRCPY.exists():raise SystemExit('Нужен python3 -m handshake.prepare_obs_audio')
    ensure_sinks();children={};logs={key:deque(maxlen=10) for key in INPUTS};configured=False;started=time.monotonic();last_write=0
    def interrupt(*args):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    # Prevent a second manager from duplicating sound in the private buses.
    import fcntl
    lock=open(CONFIG.with_name('audio.lock'),'w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    try:
        while enabled():
            obs_running=subprocess.run(['pgrep','-x','obs'],stdout=subprocess.DEVNULL).returncode==0
            if not obs_running:
                if configured or time.monotonic()-started>45:break
                time.sleep(.5);continue
            if not configured:
                try:configure_obs();configured=True;print('OBS audio: Quest microphone + duplicated NPC playback; no local recording',flush=True)
                except (OSError,RuntimeError,ValueError,websocket.WebSocketException) as error:
                    now=time.monotonic()
                    if now-last_write>5:
                        print('OBS audio waiting: '+str(error),flush=True)
                        STATUS.write_text(json.dumps(dict(running=False,state='waiting_for_obs',timestamp=now,pids={},routed=[],error=str(error)))+'\n');last_write=now
                    time.sleep(1);continue
            if children and any(c.poll() is not None for c in children.values()):stop(children);children={};time.sleep(1)
            if not children:
                device=serial()
                if device:
                    children={label:capture(label,device,logs[label]) for label in INPUTS}
            routed=route(children) if children else {}
            now=time.monotonic()
            if now-last_write>1:
                STATUS.write_text(json.dumps(dict(running=True,timestamp=now,serial=device if children else None,pids={k:c.pid for k,c in children.items()},routed=list(routed),logs={k:list(v)[-3:] for k,v in logs.items()}),ensure_ascii=False)+'\n');last_write=now
            time.sleep(.25)
    except KeyboardInterrupt:pass
    finally:
        stop(children)
        STATUS.write_text(json.dumps(dict(running=False,timestamp=time.monotonic(),pids={},routed=[]))+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__);toggle=parser.add_mutually_exclusive_group();toggle.add_argument('--enable',action='store_true');toggle.add_argument('--disable',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args()
    CONFIG.parent.mkdir(parents=True,exist_ok=True)
    if args.enable or args.disable:
        CONFIG.write_text(json.dumps({'enabled':bool(args.enable),'source':'quest'}))
    if args.enable:
        ensure_sinks();active=configure_obs();print('Quest audio inputs configured. Stream active:',active)
    if args.run:run()


if __name__=='__main__':main()
