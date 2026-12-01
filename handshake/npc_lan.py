"""Paired Quest-to-laptop voice over direct LAN HTTP, independent of ADB reverse.

Project credentials remain in the existing loopback worker. The headset gets
only a separate device capability, provisioned once into its private app data.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

CONFIG = Path.home()/'.local/state/g1-npc/quest_lan.json'
PORT = 8794


def private_ipv4(value):
    ip=ipaddress.ip_address(value)
    return ip.version==4 and (ip.is_loopback or any(ip in ipaddress.ip_network(net) for net in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16')))


def route_host(quest):
    address=ipaddress.ip_address(quest)
    if not private_ipv4(quest):
        raise ValueError('Quest must have a private IPv4 address')
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
        probe.connect((str(address),10082))
        return probe.getsockname()[0]


def prepare_config(quest, path=CONFIG, host=None, port=PORT, allowed_clients=None):
    host=host or route_host(quest)
    if not private_ipv4(host):
        raise ValueError('Voice gateway binds a private interface only')
    path=Path(path);path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    try:
        previous=json.loads(path.read_text())
    except (OSError,ValueError):previous={}
    token=previous.get('token') if previous.get('quest')==quest else None
    if not isinstance(token,str) or not 32<=len(token)<=128:
        token=secrets.token_urlsafe(32)
    proxy_token=previous.get('proxy_token') or secrets.token_urlsafe(32)
    result=dict(host=host,port=port,token=token,proxy_token=proxy_token,quest=quest,
                allowed_clients=allowed_clients or previous.get('allowed_clients') or [quest])
    temporary=path.with_suffix('.tmp')
    fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:json.dump(result,stream)
    os.chmod(temporary,0o600);os.replace(temporary,path)
    return result


def pair_quest(serial, config, adb_run=None):
    """One-time provisioning over existing ADB; capability only on stdin, not argv."""
    import subprocess
    package='com.oculus.xrsamples.xrbodyfaceeyesocial'
    command=f"run-as {package} sh -c 'umask 077; mkdir -p files; cat > files/npc_lan.json.tmp && mv files/npc_lan.json.tmp files/npc_lan.json'"
    runner=adb_run or subprocess.run
    device={key:config[key] for key in ('host','port','token')}
    device['server']=config.get('server',config['host'])
    result=runner(['adb','-s',serial,'shell',command],input=json.dumps(device).encode(),capture_output=True,timeout=8)
    if result.returncode:
        raise RuntimeError('Не удалось сохранить Wi-Fi pairing в приватных данных Quest. Нужен debug APK с NPC LAN transport.')


class LanVoice:
    def __init__(self,config,backend_port=8791):
        self.config=config
        self.base=f'http://127.0.0.1:{backend_port}'
        self.http=build_opener(ProxyHandler({}))
        self.stats_lock=threading.Lock();self.quest_requests=0;self.proxy_requests=0;self.last_quest=None
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def reply(self,status,raw):
                self.send_response(status)
                self.send_header('Content-Type','application/json; charset=utf-8')
                self.send_header('Content-Length',str(len(raw)))
                self.send_header('Cache-Control','no-store')
                self.send_header('X-Content-Type-Options','nosniff')
                self.end_headers()
                try:self.wfile.write(raw)
                except (BrokenPipeError,ConnectionResetError):pass
            def execute(self):
                token=self.headers.get('X-G1-Voice-Token','')
                proxy_token=self.headers.get('X-G1-Proxy-Token','')
                proxy=bool(config.get('proxy_token')) and proxy_token.isascii() and secrets.compare_digest(proxy_token,config['proxy_token'])
                local_health=self.path=='/health' and self.client_address[0] in (config['host'],'127.0.0.1')
                allowed=set(config.get('allowed_clients',[config['quest']]))|{config['quest']}
                if (self.client_address[0] not in allowed and not local_health) or (not proxy and (not token.isascii() or not secrets.compare_digest(token,config['token']))):
                    return self.reply(403,b'{"error":"Unpaired voice client"}')
                if self.path=='/health' and self.command=='GET':
                    with owner.stats_lock:
                        state=dict(service='g1-npc-lan',host=config['host'],quest=config['quest'],quest_requests=owner.quest_requests,
                                   proxy_requests=owner.proxy_requests,last_quest_age=None if owner.last_quest is None else time.monotonic()-owner.last_quest)
                    return self.reply(200,json.dumps(state).encode())
                with owner.stats_lock:
                    if proxy:owner.proxy_requests+=1
                    else:owner.quest_requests+=1;owner.last_quest=time.monotonic()
                paths={'/api/state','/api/talk','/api/greeting','/api/audio','/api/text','/api/end','/api/interrupt','/api/playback'}
                if self.path not in paths or (self.command=='GET' and self.path!='/api/state'):
                    return self.reply(404,b'{"error":"Unknown voice action"}')
                try:
                    self.connection.settimeout(8)
                    body=None
                    observer=self.headers.get('X-Observer','quest') if proxy else 'quest'
                    if observer not in ('quest','player_1','player_2','player_3','player_4'):raise ValueError('Unknown observer')
                    headers={'Origin':owner.base,'X-Observer':observer}
                    if self.command=='POST':
                        length=int(self.headers.get('Content-Length','0'))
                        limit=2*1024*1024 if self.path=='/api/audio' else 8192
                        if not 0<length<=limit:return self.reply(413,b'{"error":"Voice request too large"}')
                        body=self.rfile.read(length)
                        if len(body)!=length:raise ValueError('Incomplete body')
                        if self.path=='/api/audio':
                            headers['Content-Type']='audio/wav'
                            headers['X-Session']=self.headers.get('X-Session','')
                            headers['X-Audio-Format']=self.headers.get('X-Audio-Format','wav')
                            if self.headers.get('X-Reply-Generation') is not None:
                                headers['X-Reply-Generation']=str(int(self.headers['X-Reply-Generation']))
                        else:
                            data=json.loads(body)
                            if not isinstance(data,dict):raise ValueError('Expected object')
                            if self.path=='/api/talk':data.update(observer=observer,require_world=True)
                            body=json.dumps(data).encode();headers['Content-Type']='application/json'
                    request=Request(owner.base+self.path,data=body,headers=headers)
                    try:
                        with owner.http.open(request,timeout=115 if self.path in ('/api/audio','/api/text','/api/talk','/api/greeting') else 4) as response:
                            raw=response.read(12*1024*1024+1)
                            if len(raw)>12*1024*1024:raise ValueError('Reply bound')
                            self.reply(response.status,raw)
                    except HTTPError as error:
                        self.reply(error.code,error.read(8192))
                except (ValueError,TypeError):self.reply(400,b'{"error":"Invalid voice request"}')
                except (URLError,TimeoutError,OSError):
                    self.reply(503,json.dumps({'error':'Нет связи с локальным NPC-сервером ноутбука. Wi-Fi канал работает.'},ensure_ascii=False).encode())
            do_GET=execute
            do_POST=execute
        self.server=ThreadingHTTPServer((config['host'],config['port']),Handler)
        self.thread=None
    def start(self):
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True,name='npc-lan')
        self.thread.start()
    def close(self):
        self.server.shutdown();self.server.server_close()
        if self.thread:self.thread.join(timeout=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quest-host',required=True)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--allow-client',action='append')
    parser.add_argument('--bind-host',help='Explicit LAN interface, independent of server VPN routes')
    args=parser.parse_args()
    config=prepare_config(args.quest_host,args.config,host=args.bind_host,allowed_clients=args.allow_client)
    gateway=LanVoice(config)
    print(f"Quest voice LAN: http://{config['host']}:{config['port']} — paired device only; no ADB audio tunnel",flush=True)
    try:gateway.server.serve_forever()
    except KeyboardInterrupt:pass
    finally:gateway.server.server_close()


if __name__=='__main__':main()
