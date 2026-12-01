"""Authenticated loopback datagrams; never HTTP/inference in the physics loop."""
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import socket
import threading
import time

from .npc_dialogue import Focus, register_catalog

KEY_PATH = Path.home()/'.local/state/g1-npc/ipc.key'
WORLD_PORT = 10093
BRAIN_PORT = 10092


def ipc_key(path=KEY_PATH):
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, 'wb') as file:
            file.write(secrets.token_bytes(32))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as file:
        key = file.read()
    if len(key) != 32:
        raise ValueError('Invalid IPC key file')
    return key


def encode(key, message):
    payload = json.dumps(message, separators=(',', ':'), allow_nan=False).encode()
    return hmac.digest(key, payload, 'sha256') + payload


def decode(key, raw, now):
    if len(raw) > 16384 or len(raw) < 33 or not hmac.compare_digest(raw[:32], hmac.digest(key, raw[32:], 'sha256')):
        raise ValueError('Invalid IPC authentication')
    message = json.loads(raw[32:])
    if not isinstance(message, dict) or type(message.get('stamp')) not in (int, float):
        raise ValueError('Invalid IPC envelope')
    if not math.isfinite(message['stamp']) or abs(now-message['stamp']) > .75:
        raise ValueError('Stale IPC envelope')
    return message


class WorldLink:
    def __init__(self, port=WORLD_PORT, brain_port=BRAIN_PORT):
        self.key = ipc_key()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(('127.0.0.1', port))
        self.socket.setblocking(False)
        self.brain_port = brain_port
        self.focus = Focus(grace=3.)
        self.observer_focus = {}
        self.command = None
        self.last_receive = self.last_send = -math.inf
        self.sequence = -math.inf

    def tick(self, candidate, eligible, focus_source='torso', observers=None, catalog=None):
        now = time.monotonic()
        focused = self.focus.update(candidate, now)
        observer_states={'quest':dict(focus=focused,eligible=eligible,focus_source=focus_source)}
        for owner,view in (observers or {}).items():
            focus=self.observer_focus.setdefault(owner,Focus(grace=3.))
            observer_states[owner]=dict(focus=focus.update(view['candidate'],now),eligible=view['eligible'],focus_source='desktop_mouse')
        for owner in set(self.observer_focus)-set(observers or {}):self.observer_focus.pop(owner)
        if now-self.last_send >= .1:
            self.last_send = now
            try:
                self.socket.sendto(encode(self.key, {'stamp': now, 'focus': focused, 'eligible': eligible, 'focus_source': focus_source,'observers':observer_states,'catalog':catalog}), ('127.0.0.1', self.brain_port))
            except OSError:
                pass
        for _ in range(8):
            try:
                raw, _ = self.socket.recvfrom(16385)
            except BlockingIOError:
                break
            try:
                message = decode(self.key, raw, now)
                if message['stamp'] <= self.sequence:
                    continue
                self.sequence = message['stamp']
                npc = message.get('npc')
                owner=message.get('observer','quest')
                owner_eligible=observer_states.get(owner,{}).get('eligible',[])
                if npc in owner_eligible and message.get('state') in ('WAITING', 'LISTENING', 'THINKING', 'SPEAKING'):
                    self.command = message
                    self.last_receive = now
                else:
                    self.command = None
            except (ValueError, KeyError, TypeError):
                continue
        if now-self.last_receive > .5 or not self.command or self.command.get('npc') not in observer_states.get(self.command.get('observer','quest'),{}).get('eligible',[]):
            self.command = None
        # Local attention reacts even when inference is offline.
        return (self.command['npc'] if self.command else focused), self.command

    def close(self):
        self.socket.close()


class BrainLink:
    def __init__(self, port=BRAIN_PORT, world_port=WORLD_PORT, bind='127.0.0.1', world_host='127.0.0.1', wall_clock=False):
        self.key = ipc_key()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((bind, port))
        self.socket.settimeout(.1)
        self.world_port = world_port
        self.world_host = world_host
        self.clock = time.time if wall_clock else time.monotonic
        self.lock = threading.Lock()
        self.current = {}
        self.last = -math.inf
        self.stop = threading.Event()
        self.thread = None

    def snapshot(self,observer='quest'):
        with self.lock:
            connected = self.clock()-self.last < .75
            view=self.current.get('observers',{}).get(observer,self.current if observer=='quest' else {})
            return {'connected': connected, 'focus': view.get('focus') if connected else None,
                    'eligible': list(view.get('eligible', [])) if connected else [],
                    'npc_ids':[row['id'] for row in (self.current.get('catalog') or []) if isinstance(row,dict) and isinstance(row.get('id'),str)] or ['walker_blue','walker_amber'],
                    'focus_source': view.get('focus_source', 'torso'),'observer':observer,
                    'interaction':{row['id']:row['interaction'] for row in (self.current.get('catalog') or []) if isinstance(row,dict) and isinstance(row.get('id'),str) and isinstance(row.get('interaction'),dict)}}

    def can_talk(self, npc, observer='quest'):
        with self.lock:
            view=self.current.get('observers',{}).get(observer,self.current if observer=='quest' else {})
            return (self.clock()-self.last < .75 and view.get('focus') == npc
                    and npc in view.get('eligible', []))

    def present(self, npc, observer='quest'):
        with self.lock:
            view=self.current.get('observers',{}).get(observer,self.current if observer=='quest' else {})
            return self.clock()-self.last < .75 and npc in view.get('eligible', [])

    def start(self, conversation):
        def run():
            while not self.stop.is_set():
                now = time.monotonic()
                try:
                    raw, _ = self.socket.recvfrom(16385)
                    message = decode(self.key, raw, self.clock())
                    register_catalog(message.get('catalog'))
                    with self.lock:
                        if message['stamp'] > self.last:
                            self.current, self.last = message, message['stamp']
                except (socket.timeout, ValueError, TypeError, KeyError):
                    pass
                except OSError:
                    break
                with conversation.lock:
                    conversation.expire()
                    if conversation.session and conversation.state=='WAITING':
                        detail=self.snapshot(getattr(conversation,'observer','quest')).get('interaction',{}).get(conversation.npc,{})
                        if detail.get('state')=='ready':
                            conversation.state='LISTENING';conversation.updated=conversation.clock()
                    if conversation.session and not self.present(conversation.npc,getattr(conversation,'observer','quest')):
                        conversation.end(conversation.session)
                    command = {'stamp': self.clock(), 'npc': getattr(conversation, 'npc', None) if conversation.session else None,
                               'state': conversation.state, 'generation': conversation.generation,'observer':getattr(conversation,'observer','quest')}
                try:
                    self.socket.sendto(encode(self.key, command), (self.world_host, self.world_port))
                except OSError:
                    pass
        self.thread = threading.Thread(target=run, daemon=True, name='npc-world-ipc')
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=1)
        self.socket.close()
