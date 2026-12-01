"""OBS audio routing without hardware, network calls or live microphones."""
import json
from unittest.mock import patch,MagicMock
from . import obs_audio


def test_route_moves_only_managed_capture_processes():
    children={'mic':MagicMock(pid=10),'npc':MagicMock(pid=20)}
    sinks=[{'name':'g1_quest_mic','index':5},{'name':'g1_quest_npc','index':6}]
    streams=[{'index':1,'sink':1,'properties':{'application.process.id':'10'}},
             {'index':2,'sink':6,'properties':{'application.process.id':'20'}},
             {'index':3,'sink':1,'properties':{'application.process.id':'999'}}]
    def respond(command):
        if command==['-f','json','list','sinks']:return json.dumps(sinks)
        if command==['-f','json','list','sink-inputs']:return json.dumps(streams)
        return ''
    with patch.object(obs_audio,'pulse',side_effect=respond) as run:
        assert obs_audio.route(children)=={'mic':1,'npc':2}
        commands=[c.args[0] for c in run.call_args_list]
        assert ['move-sink-input','1','g1_quest_mic'] in commands
        assert not any(c[0]=='move-sink-input' and c[1] in ('2','3') for c in commands)
        assert not any('set-default' in c[0] for c in commands)


def test_sources_are_shared_in_all_scenes_without_starting_stream():
    state={'one':[],'two':[]};calls=[]
    class FakeObs:
        def close(self):pass
        def call(self,kind,**data):
            calls.append((kind,data))
            if kind=='GetSceneCollectionList':return {'currentSceneCollectionName':'G1 Live'}
            if kind=='GetSceneList':return {'scenes':[{'sceneName':x} for x in state]}
            if kind=='GetInputList':return {'inputs':[]}
            if kind=='CreateInput':state[data['sceneName']].append({'sourceName':data['inputName']})
            if kind=='GetSourceFilterList':return {'filters':[]}
            if kind=='GetSceneItemList':return {'sceneItems':state[data['sceneName']]}
            if kind=='CreateSceneItem':state[data['sceneName']].append({'sourceName':data['sourceName']})
            if kind=='GetStreamStatus':return {'outputActive':False}
            return {}
    with patch('handshake.obs_control.Obs',FakeObs):assert obs_audio.configure_obs() is False
    assert all(len(items)==2 for items in state.values())
    assert sum(k=='CreateInput' for k,_ in calls)==2
    assert not any(k.startswith('Start') for k,_ in calls)
    assert sum(k=='SetInputAudioMonitorType' and v['monitorType']=='OBS_MONITORING_TYPE_NONE' for k,v in calls)==2


def test_capture_does_not_create_video_recordings_and_keeps_headset_playback():
    with patch.object(obs_audio.subprocess,'Popen') as start,patch.object(obs_audio.threading,'Thread'):
        obs_audio.capture('npc','quest-usb',[])
        command=start.call_args.args[0]
        assert '--audio-dup' in command and '--audio-source=playback' in command
        assert '--no-control' in command and '--no-video' in command
        assert not any(c.startswith('--record') for c in command)
        obs_audio.capture('mic','quest-usb',[])
        assert '--audio-source=mic-voice-communication' in start.call_args.args[0]


def test_disappearing_pulse_stream_does_not_stop_audio_manager():
    import subprocess
    streams=[{'index':8,'sink':1,'properties':{'application.process.id':'10'}}]
    sinks=[{'name':'g1_quest_mic','index':5},{'name':'g1_quest_npc','index':6}]
    def respond(command):
        if command==['-f','json','list','sinks']:return json.dumps(sinks)
        if command==['-f','json','list','sink-inputs']:return json.dumps(streams)
        raise subprocess.CalledProcessError(1,['pactl',*command])
    with patch.object(obs_audio,'pulse',side_effect=respond):
        assert obs_audio.route({'mic':MagicMock(pid=10)})=={}
        streams[0]['sink']=5
        assert obs_audio.route({'mic':MagicMock(pid=10)})=={'mic':8}
