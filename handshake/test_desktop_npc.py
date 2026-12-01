"""Multi-observer focus and lease-owned NPC proxy; no cloud requests."""
import json,threading,time
from http.server import ThreadingHTTPServer
import pytest
from .desktop_lan import Lobby
from .desktop_npc import DesktopNpc
from .npc_dialogue import Conversation
from .npc_voice_server import App,handler_for
from . import npc_world_link as link


def test_two_observers_keep_distinct_focus_and_talk_lease(monkeypatch):
 monkeypatch.setattr(link,'ipc_key',lambda:b'm'*32)
 w=link.WorldLink(port=0,brain_port=0);b=link.BrainLink(port=0,world_port=w.socket.getsockname()[1]);w.brain_port=b.socket.getsockname()[1]
 w.observer_focus['player_1']=link.Focus(dwell=0,grace=0)
 c=Conversation();b.start(c)
 def send(present=True):w.tick(None,[],observers={'player_1':dict(candidate='walker_blue' if present else None,eligible=['walker_blue'] if present else [])})
 try:
  until=time.monotonic()+2
  while not b.can_talk('walker_blue','player_1') and time.monotonic()<until:send();time.sleep(.01)
  assert b.can_talk('walker_blue','player_1') and not b.can_talk('walker_blue')
  session=c.begin('walker_blue');c.observer='player_1'
  until=time.monotonic()+1;command=None
  while not command and time.monotonic()<until:
   _,command=w.tick(None,[],observers={'player_1':dict(candidate='walker_blue',eligible=['walker_blue'])});time.sleep(.01)
  assert command['observer']=='player_1' and command['npc']=='walker_blue'
  until=time.monotonic()+1
  while c.session and time.monotonic()<until:send(False);time.sleep(.01)
  assert c.session is None
 finally:b.close();w.close()


def test_proxy_binds_session_to_player_and_forces_local_backend():
 class World:
  def snapshot(self,observer='quest'):return dict(connected=True,focus='walker_blue' if observer=='player_1' else None,observer=observer)
  def can_talk(self,npc,observer='quest'):return npc=='walker_blue' and observer=='player_1'
 app=App(world=World());server=ThreadingHTTPServer(('127.0.0.1',0),handler_for(app));server.expected_host='127.0.0.1:'+str(server.server_port)
 worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
 lobby=Lobby(2);_,a=lobby.join(lobby.token);_,b=lobby.join(lobby.token);bridge=DesktopNpc(lobby,server.server_port)
 try:
  assert bridge.forward(a,'state')['world']['focus']=='walker_blue'
  assert bridge.forward(b,'state')['world']['focus'] is None
  with pytest.raises(ValueError):bridge.forward(b,'talk',dict(npc='walker_blue',mode='cloud'))
  result=bridge.forward(a,'talk',dict(npc='walker_blue',mode='cloud'))
  assert 'session' not in result and app.conversation.observer=='player_1' and app.mode=='local'
  with pytest.raises(ValueError):bridge.forward(b,'text',dict(text='Перехватить разговор'))
  result=bridge.forward(a,'text',dict(text='Где спортзал?'))
  assert result['answer'] and 'session' not in result
  bridge.forward(a,'end',{});assert app.conversation.session is None
 finally:server.shutdown();server.server_close();worker.join(timeout=2)
