import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from .npc_voice_server import App, handler_for


def test_world_menu_and_rejections_explain_supported_npc_range_focus_and_pause():
    class World:
        view = dict(connected=True, focus=None, eligible=[])
        def snapshot(self, observer='quest'):
            return self.view
        def can_talk(self, npc, observer='quest'):
            return self.view.get('focus') == npc and npc in self.view.get('eligible', [])
    world = World()
    app = App(world=world)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(app))
    server.expected_host = f'127.0.0.1:{server.server_port}'
    base = 'http://'+server.expected_host
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def rejected(npc):
        request = Request(base+'/api/talk', json.dumps({'npc': npc}).encode(), headers={'Origin': base})
        with pytest.raises(HTTPError) as error:
            urlopen(request, timeout=2)
        return json.load(error.value)['error']
    try:
        with urlopen(base+'/api/state') as response:
            assert set(json.load(response)['personas']) == {'walker_blue', 'walker_amber'}
        assert 'не выбран в мире' in rejected('bartender')
        assert '3 м' in rejected('walker_blue')
        world.view['eligible'] = ['walker_blue']
        assert '1 секунды' in rejected('walker_blue')
        world.view['connected'] = False
        assert 'связи с миром' in rejected('walker_blue')
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_native_greeting_audio_and_two_followup_turns():
    import base64
    import io
    import wave
    from .npc_voice_server import LocalBackend
    output=io.BytesIO()
    with wave.open(output,'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(16000)
        audio.writeframes(b'\x00\x10'*1600)
    wav=output.getvalue()
    class Backend(LocalBackend):
        def speak(self,text):return wav
    app=App(Backend())
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(app))
    server.expected_host=f'127.0.0.1:{server.server_port}'
    base='http://'+server.expected_host
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def post(path,body):
        with urlopen(Request(base+path,json.dumps(body).encode(),headers={'Origin':base}),timeout=2) as response:
            return json.load(response)
    try:
        greeting=post('/api/talk',dict(npc='walker_blue',speak_greeting=True))
        token=greeting['session']
        assert base64.b64decode(greeting['audio'])==wav
        assert app.conversation.speech['duration']==.1
        post('/api/playback',dict(session=token,generation=greeting['generation'],playing=True))
        post('/api/playback',dict(session=token,generation=greeting['generation'],playing=False))
        for text in ['Привет','Где склад?']:
            answer=post('/api/text',dict(session=token,text=text))
            assert base64.b64decode(answer['audio'])==wav
            post('/api/playback',dict(session=token,generation=answer['generation'],playing=True))
            post('/api/playback',dict(session=token,generation=answer['generation'],playing=False))
        assert len(app.conversation.history)==4
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


def test_quiet_tts_is_amplified_without_clipping():
    import array
    import io
    import wave
    from .npc_voice_server import audible_pcm
    output=io.BytesIO()
    with wave.open(output,'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(16000)
        audio.writeframes(array.array('h',[500,-500]*1600).tobytes())
    with wave.open(io.BytesIO(audible_pcm(output.getvalue()))) as audio:
        values=array.array('h',audio.readframes(audio.getnframes()))
    assert max(values)==2000 and min(values)==-2000


def test_barge_in_waits_for_old_worker_and_rejects_stale_queued_turn():
    from concurrent.futures import ThreadPoolExecutor
    import time
    from .npc_voice_server import LocalBackend
    entered,release=threading.Event(),threading.Event()
    class Backend(LocalBackend):
        def reply(self,npc,messages):
            if messages[-1]['content']=='old':
                entered.set();assert release.wait(3)
            return 'answer'
    app=App(Backend());c=app.conversation;token=c.begin('walker_blue')
    with ThreadPoolExecutor(max_workers=3) as pool:
        old=pool.submit(app.respond,token,'old')
        assert entered.wait(1)
        c.interrupt(token);stale_generation=c.generation
        stale=pool.submit(app.respond,token,'stale',expected_generation=stale_generation)
        c.interrupt(token);latest_generation=c.generation
        latest=pool.submit(app.respond,token,'latest',expected_generation=latest_generation)
        release.set()
        for task in (old,stale):
            with pytest.raises(ValueError):task.result(timeout=3)
        assert latest.result(timeout=3)['answer']=='answer'
        assert c.history==[dict(role='user',content='latest'),dict(role='assistant',content='answer')]


def test_stop_before_talk_waits_for_world_ack_before_any_greeting_or_microphone():
    from .npc_voice_server import LocalBackend
    class World:
        def snapshot(self,observer='quest'):
            return dict(connected=True,focus='walker_blue',eligible=['walker_blue'],interaction={
                'walker_blue':dict(state='stopping'),'moves_dancer_a':dict(state='unsupported',reason='No qualified idle transition')})
        def can_talk(self,npc,observer='quest'):return True
    class Backend(LocalBackend):
        def speak(self,text):raise AssertionError('No greeting before world acknowledges stop')
    app=App(Backend(),World())
    server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(app));server.expected_host=f'127.0.0.1:{server.server_port}'
    base='http://'+server.expected_host
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def post(path,body):
        with urlopen(Request(base+path,json.dumps(body).encode(),headers={'Origin':base}),timeout=2) as response:return json.load(response)
    try:
        with pytest.raises(HTTPError):post('/api/talk',dict(npc='moves_dancer_a',stop_before_talk=True))
        result=post('/api/talk',dict(npc='walker_blue',stop_before_talk=True,speak_greeting=True))
        assert result['pending'] and app.conversation.state=='WAITING'
        token=result['session']
        with pytest.raises(HTTPError):post('/api/greeting',dict(session=token))
        with pytest.raises(ValueError):app.respond(token,text='not yet')
        # Cancellation is possible during the pending phase, with no microphone open.
        post('/api/end',dict(session=token))
        assert app.conversation.session is None
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)
