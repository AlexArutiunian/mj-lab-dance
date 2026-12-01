"""LAN browser leases and mailboxes. Network threads never touch MuJoCo."""
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import ipaddress
import json
import math
import secrets
import threading
import time
from urllib.parse import urlsplit

KEYS = {'KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight'}

@dataclass
class Slot:
    lease: str = ''
    seen: float = -math.inf
    keys: frozenset = frozenset()
    yaw: float = math.pi/2
    pitch: float = 0.
    view: str = 'third'
    reset: bool = False
    sequence: int = -1
    jpeg: bytes = b''
    frame_id: int = 0
    status: dict = field(default_factory=dict)

class Lobby:
    def __init__(self, count, clock=time.monotonic):
        if not 1 <= count <= 4: raise ValueError('1..4 desktop players supported')
        self.slots = [Slot() for _ in range(count)]
        self.clock = clock
        self.token = secrets.token_urlsafe(24)
        self.condition = threading.Condition()
        self.closed = False

    def join(self, token, lease=''):
        if not secrets.compare_digest(str(token), self.token): raise PermissionError('Неверная ссылка входа')
        with self.condition:
            now = self.clock()
            for i, slot in enumerate(self.slots):
                if lease and secrets.compare_digest(slot.lease, lease) and now-slot.seen < 60:
                    slot.seen = now
                    return i, slot.lease
            for i, slot in enumerate(self.slots):
                if not slot.lease or now-slot.seen >= 60:
                    # Ownership changes clear input and frames, not physical state.
                    self.slots[i] = Slot(lease=secrets.token_urlsafe(24), seen=now)
                    return i, self.slots[i].lease
            raise OverflowError('Все места заняты. Повтори через минуту после выхода игрока.')

    def index(self, lease):
        with self.condition:
            for i, slot in enumerate(self.slots):
                if lease and secrets.compare_digest(slot.lease, lease) and self.clock()-slot.seen < 60: return i
        raise PermissionError('Войди по ссылке с сервера')

    def input(self, lease, message):
        i = self.index(lease)
        seq = message.get('seq')
        keys = message.get('keys', [])
        yaw, pitch = message.get('yaw', 0), message.get('pitch', 0)
        view = message.get('view', 'third')
        if (type(seq) is not int or not 0 <= seq < 2**53 or not isinstance(keys, list) or len(keys)>12
            or any(not isinstance(k, str) or k not in KEYS for k in keys)
            or type(yaw) not in (int,float) or type(pitch) not in (int,float)
            or not math.isfinite(yaw) or not math.isfinite(pitch) or abs(yaw)>1e6
            or view not in ('first','third') or type(message.get('reset',False)) is not bool):
            raise ValueError('Некорректная команда')
        with self.condition:
            slot = self.slots[i]
            # Recheck ownership after parsing; a stale client cannot own a reused slot.
            if slot.lease != lease: raise PermissionError('Место уже освобождено')
            if seq > slot.sequence:
                slot.sequence = seq; slot.seen = self.clock(); slot.keys = frozenset(keys)
                slot.yaw = math.remainder(yaw, 2*math.pi); slot.pitch = max(-1.1,min(1.1,pitch))
                slot.view = view; slot.reset |= message.get('reset',False)
            return dict(player=i+1, **slot.status)

    def command(self, i):
        with self.condition:
            slot = self.slots[i]; active = bool(slot.lease) and self.clock()-slot.seen < .35
            result = dict(keys=slot.keys if active else frozenset(), yaw=slot.yaw, pitch=slot.pitch,
                          view=slot.view, active=active, occupied=bool(slot.lease) and self.clock()-slot.seen<60, reset=slot.reset)
            slot.reset = False
            return result

    def views(self):
        with self.condition:
            return [(i,s.view,s.yaw,s.pitch) for i,s in enumerate(self.slots) if s.lease and self.clock()-s.seen<1.]

    def publish(self, i, jpeg, status):
        with self.condition:
            slot = self.slots[i]; slot.jpeg = jpeg; slot.frame_id += 1; slot.status = status
            self.condition.notify_all()

    def close(self):
        with self.condition: self.closed=True; self.condition.notify_all()

class LanServer:
    def __init__(self, lobby, host='0.0.0.0', port=8771,npc_port=8791):
        self.lobby = lobby
        from .desktop_npc import DesktopNpc
        npc=DesktopNpc(lobby,npc_port)
        page = Path(__file__).with_name('desktop_lan.html').read_bytes()
        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'
            def log_message(self, *args): pass
            def lease(self):
                cookie=SimpleCookie(); cookie.load(self.headers.get('Cookie',''))
                return cookie['g1_player'].value if 'g1_player' in cookie else ''
            def allowed(self):
                ip=ipaddress.ip_address(self.client_address[0])
                if not (ip.is_private or ip.is_loopback): raise PermissionError('Только локальная сеть')
                origin=self.headers.get('Origin')
                if origin and urlsplit(origin).netloc != self.headers.get('Host'): raise PermissionError('Origin')
            def reply(self, status, data, mime='application/json', cookie=None):
                self.send_response(status); self.send_header('Content-Type',mime)
                self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store')
                self.send_header('X-Content-Type-Options','nosniff')
                if cookie: self.send_header('Set-Cookie',f'g1_player={cookie}; HttpOnly; SameSite=Strict; Path=/')
                self.end_headers(); self.wfile.write(data)
            def do_POST(self):
                try:
                    self.connection.settimeout(3)
                    self.allowed()
                    length=int(self.headers.get('Content-Length','0'))
                    if not 0 < length <= (8192 if self.path.startswith('/npc/') else 2048): raise ValueError('Размер команды')
                    msg=json.loads(self.rfile.read(length))
                    if not isinstance(msg,dict): raise ValueError('Ожидается объект')
                    if self.path=='/join':
                        i,lease=lobby.join(msg.get('token',''),self.lease())
                        with lobby.condition:
                            slot=lobby.slots[i]
                            result=dict(player=i+1,seq=slot.sequence+1,yaw=slot.yaw,pitch=slot.pitch,view=slot.view)
                        self.reply(200,json.dumps(result).encode(),cookie=lease)
                    elif self.path=='/input':
                        self.reply(200,json.dumps(lobby.input(self.lease(),msg)).encode())
                    elif self.path.startswith('/npc/'):
                        self.reply(200,json.dumps(npc.forward(self.lease(),self.path.removeprefix('/npc/'),msg)).encode())
                    else: self.reply(404,b'{}')
                except (PermissionError,OverflowError,ValueError,TypeError) as error:
                    self.reply(403 if isinstance(error,PermissionError) else 409 if isinstance(error,OverflowError) else 400,
                               json.dumps(dict(error=str(error)),ensure_ascii=False).encode())
                except (BrokenPipeError,ConnectionResetError): pass
            def do_GET(self):
                try:
                    self.allowed()
                    if self.path in ('/','/favicon.ico'):
                        self.reply(200,page,'text/html; charset=utf-8'); return
                    if self.path=='/npc/state':
                        self.reply(200,json.dumps(npc.forward(self.lease(),'state')).encode());return
                    if urlsplit(self.path).path!='/video': self.reply(404,b'{}'); return
                    lease=self.lease(); i=lobby.index(lease)
                    self.send_response(200)
                    self.send_header('Content-Type','multipart/x-mixed-replace; boundary=g1frame')
                    self.send_header('Cache-Control','no-store'); self.end_headers()
                    frame=-1
                    while not lobby.closed:
                        with lobby.condition:
                            lobby.condition.wait_for(lambda:lobby.closed or lobby.slots[i].frame_id!=frame,timeout=2)
                            slot=lobby.slots[i]
                            if slot.lease!=lease or lobby.clock()-slot.seen>=60: break
                            if slot.frame_id==frame or not slot.jpeg:
                                frame=slot.frame_id
                                continue
                            frame=slot.frame_id; jpeg=slot.jpeg
                        self.wfile.write(b'--g1frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n')
                        self.wfile.flush()
                    self.close_connection=True
                except PermissionError as error: self.reply(403,json.dumps(dict(error=str(error))).encode())
                except ValueError as error:self.reply(400,json.dumps(dict(error=str(error)),ensure_ascii=False).encode())
                except (BrokenPipeError,ConnectionResetError,TimeoutError): pass
        self.server = ThreadingHTTPServer((host,port), Handler)
        self.server.daemon_threads=True
        self.thread = threading.Thread(target=self.server.serve_forever,daemon=True,name='lan-http')
    def start(self): self.thread.start()
    def close(self):
        self.lobby.close(); self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=3)
