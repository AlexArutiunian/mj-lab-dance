import io,json,socket,threading,time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request,urlopen
import pytest
from .npc_lan import LanVoice,prepare_config,pair_quest
from .npc_voice_server import App,LocalBackend,handler_for
from .npc_cloud import Budget
from .npc_world_link import encode,decode
from . import npc_ipc_relay


def test_pairing_is_private_persistent_and_never_puts_credentials_in_argv(tmp_path):
    path=tmp_path/'pair.json'
    config=prepare_config('10.42.0.119',path,host='192.168.0.109')
    assert prepare_config('10.42.0.119',path,host='192.168.0.109')['token']==config['token']
    assert path.stat().st_mode&0o777==0o600
    calls=[]
    def run(args,**kwargs):calls.append((args,kwargs));return SimpleNamespace(returncode=0)
    pair_quest('test-device',config,run)
    args,kwargs=calls[0]
    assert config['token'] not in ' '.join(args)
    device=json.loads(kwargs['input'])
    assert set(device)=={'host','port','token','server'} and 'proxy_token' not in device
    with pytest.raises(ValueError):prepare_config('10.42.0.119',path,host='198.18.109.1')


def test_lan_auth_and_observer_separation_forward_text_audio_without_models():
    class World:
        def snapshot(self,observer='quest'):return dict(connected=True,focus='walker_blue',eligible=['walker_blue'],observer=observer)
        def can_talk(self,npc,observer='quest'):return npc=='walker_blue'
    class Backend(LocalBackend):
        def transcribe(self,audio,suffix):
            assert audio==b'synthetic PCM upload' and suffix=='wav'
            return 'Привет'
    app=App(Backend(),World())
    backend=ThreadingHTTPServer(('127.0.0.1',0),handler_for(app))
    backend.expected_host=f'127.0.0.1:{backend.server_port}'
    worker=threading.Thread(target=backend.serve_forever,daemon=True);worker.start()
    config=dict(host='127.0.0.1',port=0,quest='127.0.0.1',token='d'*43,proxy_token='p'*43)
    gateway=LanVoice(config,backend.server_port);gateway.start()
    base=f'http://127.0.0.1:{gateway.server.server_port}'
    def request(path,body=None,token='device',observer='player_2',extra=None):
        headers={'X-Observer':observer}
        if token=='device':headers['X-G1-Voice-Token']=config['token']
        elif token=='proxy':headers['X-G1-Proxy-Token']=config['proxy_token']
        headers.update(extra or {})
        raw=body if isinstance(body,bytes) else json.dumps(body).encode() if body is not None else None
        with urlopen(Request(base+path,data=raw,headers=headers),timeout=3) as response:return json.load(response)
    try:
        with pytest.raises(HTTPError) as error:request('/api/state',token=None)
        assert error.value.code==403
        assert request('/api/state')['world']['observer']=='quest'
        assert request('/api/state',token='proxy')['world']['observer']=='player_2'
        session=request('/api/talk',{'npc':'walker_blue','observer':'player_2'})['session']
        assert app.conversation.observer=='quest'
        fence=request('/api/interrupt',{'session':session})['generation']
        with pytest.raises(HTTPError) as error:
            request('/api/audio',b'synthetic PCM upload',extra={'X-Session':session,'X-Audio-Format':'wav','X-Reply-Generation':str(fence-1)})
        assert error.value.code==400
        result=request('/api/audio',b'synthetic PCM upload',extra={'X-Session':session,'X-Audio-Format':'wav','X-Reply-Generation':str(fence)})
        assert result['text']=='Привет' and result['answer']
        request('/api/end',{'session':session})
    finally:
        gateway.close();backend.shutdown();backend.server_close();worker.join(timeout=2)


def test_relay_translates_clock_domains_and_preserves_observer_identity(monkeypatch):
    key=b'r'*32
    monkeypatch.setattr(npc_ipc_relay,'ipc_key',lambda:key)
    remote=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);remote.bind(('127.0.0.1',0));remote.settimeout(1)
    world=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);world.bind(('127.0.0.1',0));world.settimeout(1)
    relay=npc_ipc_relay.Relay('127.0.0.1','127.0.0.1',local_port=0,reply_port=0,remote_port=remote.getsockname()[1],world_port=world.getsockname()[1])
    try:
        world.sendto(encode(key,dict(stamp=time.monotonic(),focus='walker_blue')),relay.local.getsockname())
        relay.tick()
        raw,peer=remote.recvfrom(16384)
        assert decode(key,raw,time.time())['focus']=='walker_blue'
        remote.sendto(encode(key,dict(stamp=time.time(),npc='walker_blue',state='LISTENING',observer='player_1')),peer)
        relay.tick()
        raw,_=world.recvfrom(16384)
        assert decode(key,raw,time.monotonic())['observer']=='player_1'
    finally:relay.close();remote.close();world.close()


def test_moved_budget_blocks_laptop_calls_without_resetting_history(tmp_path):
    budget=Budget(tmp_path/'budget.sqlite3')
    call=budget.reserve();budget.settle(call,dict(input_tokens=10,output_tokens=10))
    previous=budget.summary()['reserved_or_spent_usd']
    budget.path.with_suffix('.sqlite3.remote').write_text('192.168.0.109')
    with pytest.raises(ValueError,match='remote'):budget.reserve()
    assert budget.summary()['reserved_or_spent_usd']==previous


def test_ssh_relay_handles_partial_frames_without_touching_live_ports(monkeypatch):
    import subprocess,sys,select
    key=b's'*32
    monkeypatch.setattr(npc_ipc_relay,'ipc_key',lambda:key)
    actual_popen=subprocess.Popen
    echo='''import sys,struct,time
r=sys.stdin.buffer;w=sys.stdout.buffer
while True:
 h=r.read(4)
 if not h:break
 n=struct.unpack('<I',h)[0];data=r.read(n)
 w.write(h[:3]);w.flush();time.sleep(.01)
 w.write(h[3:]+data);w.flush()
'''
    def fake_ssh(args,**kwargs):
        assert args[0]=='ssh' and 'test@remote' in args
        return actual_popen([sys.executable,'-u','-c',echo],**kwargs)
    monkeypatch.setattr(npc_ipc_relay.subprocess,'Popen',fake_ssh)
    world=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);world.bind(('127.0.0.1',0));world.settimeout(1)
    relay=npc_ipc_relay.SshRelay('test@remote',local_port=0,world_port=world.getsockname()[1])
    try:
        world.sendto(encode(key,dict(stamp=time.monotonic(),observer='quest',focus='bartender')),relay.local.getsockname())
        until=time.monotonic()+2
        while time.monotonic()<until:
            relay.tick(.05)
            if select.select([world],[],[],0)[0]:break
        raw,_=world.recvfrom(16384)
        assert decode(key,raw,time.monotonic())['focus']=='bartender'
    finally:relay.close();world.close()
