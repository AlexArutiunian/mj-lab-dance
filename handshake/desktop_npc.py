"""Lease-bound LAN proxy to the existing loopback NPC service. No API credentials."""
import json,threading
from urllib.request import build_opener,ProxyHandler,Request
from urllib.error import HTTPError,URLError


class DesktopNpc:
    def __init__(self,lobby,port=8791):
        self.lobby=lobby;self.base=f'http://127.0.0.1:{port}';self.http=build_opener(ProxyHandler({}))
        self.proxy_token=None
        if port==8791:
            from .npc_lan import CONFIG
            try:
                config=json.loads(CONFIG.read_text())
                if config.get('remote'):
                    self.base=f"http://{config['host']}:{config['port']}";self.proxy_token=config['proxy_token']
            except (OSError,ValueError,KeyError):pass
        self.sessions={};self.lock=threading.Lock()
    def forward(self,lease,path,message=None):
        i=self.lobby.index(lease);observer='player_'+str(i+1)
        with self.lobby.condition:active={s.lease for s in self.lobby.slots if self.lobby.clock()-s.seen<60}
        with self.lock:self.sessions={key:value for key,value in self.sessions.items() if key in active}
        headers={'Origin':self.base,'Content-Type':'application/json','X-Observer':observer}
        if self.proxy_token:headers['X-G1-Proxy-Token']=self.proxy_token
        allowed={'state','talk','text','end','interrupt','playback'}
        if path not in allowed:raise ValueError('Unknown NPC action')
        if path=='state':body=None
        elif path=='talk':
            if not isinstance(message.get('npc'),str):raise ValueError('Choose a nearby NPC')
            body=dict(npc=message['npc'],observer=observer,require_world=True,mode='local')
        else:
            with self.lock:session=self.sessions.get(lease)
            if session is None:raise ValueError('Сначала начни разговор своим игроком')
            body=dict(session=session)
            for k in ('text','generation','playing'):
                if k in message:body[k]=message[k]
        req=Request(self.base+'/api/'+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
        try:
            with self.http.open(req,timeout=35) as r:
                raw=r.read(8*1024*1024+1)
                if len(raw)>8*1024*1024:raise ValueError('NPC reply too large')
                result=json.loads(raw)
        except HTTPError as error:
            raise ValueError('NPC: '+json.loads(error.read()).get('error','Запрос отклонён')) from None
        except (URLError,TimeoutError,OSError):
            raise ValueError('Сервис NPC недоступен. Мир продолжает работать.') from None
        if path=='talk':
            with self.lock:self.sessions[lease]=result.pop('session')
        elif path=='end':
            with self.lock:self.sessions.pop(lease,None)
        elif path=='state' and not result.get('own_session'):
            with self.lock:self.sessions.pop(lease,None)
        return result
