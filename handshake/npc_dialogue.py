"""Bounded, in-memory NPC conversations. No network or paid API at import/start."""
from dataclasses import dataclass
import math
import secrets
import threading
import time
import re


@dataclass(frozen=True)
class Persona:
    name: str
    role: str
    greeting: str
    facts: str = ""
    observation: dict = None


PERSONAS = {
    'walker_blue': Persona('Консультант — NPC', 'консультант квартала', 'Привет! Я помогу сориентироваться в квартале. Что тебя интересует?'),
    'walker_amber': Persona('Сосед — NPC', 'житель квартала', 'Привет! Как дела? Хочешь узнать о нашем районе?'),
    'bartender': Persona('Бармен', 'бармен кафе', 'Привет! Добро пожаловать в кафе. Пока могу только поговорить: наливание ещё не подключено.'),
}


def register_catalog(catalog):
    """Accept only the bounded NPC registry from authenticated local world IPC."""
    if not isinstance(catalog, list) or len(catalog) > 64:
        return
    for row in catalog:
        if not isinstance(row, dict):continue
        name, label, role = row.get('id'), row.get('label'), row.get('role')
        if (not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', name)
            or name.startswith(('player', 'desktop', 'quest'))
            or not isinstance(label, str) or not 1 <= len(label) <= 100
            or not isinstance(role, str) or not 1 <= len(role) <= 160):continue
        if name in PERSONAS or len(PERSONAS) < 64:
            from .npc_identity import identity
            display,kind,facts,greeting = identity(name,role,row.get('physical'))
            observation={}
            live=row.get('observation')
            if isinstance(live,dict):
                for key in ('mode','clip','fallen','failed','attempts','cycles','completed','success'):
                    value=live.get(key)
                    if isinstance(value,(bool,int)) or isinstance(value,str) and len(value)<=100:
                        observation[key]=value
            PERSONAS[name] = Persona(display or label,kind or role,
                greeting or f'Привет! Я {label.removesuffix(" — NPC")}. О чём хочешь поговорить?',facts,observation)


class Conversation:
    """One talk lease, generation fencing and finite history, guarded across HTTP workers."""
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.RLock()
        self.session = None
        self.generation = 0
        self.history = []
        self.state = 'IDLE'
        self.updated = clock()
        self.started = clock()
        self.speech = None
        self.playback = None
        self.capture_until = 0.

    def expire(self):
        with self.lock:
            if self.playback is not None and self.speech and self.clock()-self.playback > self.speech['duration']+1:
                self.playback = None
                self.state = 'LISTENING'
                self.updated = self.clock()
            if self.session and ((self.state in ('WAITING','LISTENING') and self.clock() - self.updated > 30 and self.clock() > self.capture_until) or self.clock() - self.started > 180):
                self.end(self.session)

    def begin(self, npc):
        with self.lock:
            self.expire()
            if npc not in PERSONAS:
                raise ValueError('Неизвестный NPC')
            if self.session:
                raise ValueError('Сначала завершите текущий разговор')
            self.session = secrets.token_urlsafe(24)
            self.npc = npc
            self.observer = 'quest'
            self.generation += 1
            self.history = []
            self.speech = self.playback = None
            self.state = 'LISTENING'
            self.updated = self.started = self.clock()
            self.capture_until = 0.
            return self.session

    def require(self, session):
        self.expire()
        if not self.session or not secrets.compare_digest(str(session), self.session):
            raise ValueError('Разговор завершён или принадлежит другому клиенту')

    def prepare(self, session, text):
        with self.lock:
            self.require(session)
            if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                raise ValueError('Ожидается текст от 1 до 2000 символов')
            self.generation += 1
            self.state = 'THINKING'
            self.updated = self.clock()
            return self.generation, self.npc, self.history[-12:] + [{'role': 'user', 'content': text.strip()}]

    def complete(self, session, generation, messages, answer):
        with self.lock:
            self.require(session)
            if generation != self.generation:
                return False
            self.history = (messages + [{'role': 'assistant', 'content': answer[:4000]}])[-12:]
            self.state = 'LISTENING'
            self.updated = self.clock()
            return True

    def interrupt(self, session, capturing=False):
        with self.lock:
            self.require(session)
            self.generation += 1
            self.state = 'LISTENING'
            self.speech = self.playback = None
            self.updated = self.clock()
            self.capture_until = self.updated+35 if capturing else 0.

    def end(self, session):
        with self.lock:
            if self.session and secrets.compare_digest(str(session), self.session):
                self.generation += 1
                self.session = None
                self.history = []
                self.state = 'IDLE'
                self.speech = self.playback = None

    def set_playback(self, session, generation, playing):
        with self.lock:
            self.require(session)
            if generation != self.generation or not self.speech:
                raise ValueError('Stale playback')
            self.playback = self.clock() if playing else None
            self.state = 'SPEAKING' if playing else 'LISTENING'
            self.updated = self.clock()


def offline_reply(npc, text):
    lower = text.lower()
    persona=PERSONAS[npc]
    if any(w in lower for w in ('умеешь','сальт','трюк','что делаешь','чем занимаешь','кто ты','что ты за','крутишь')):
        from .npc_identity import identity
        facts=persona.facts or identity(npc,persona.role)[2]
        state=persona.observation or {}
        phase={'flip':'выполняю сальто','return':'возвращаюсь на площадку','rest':'отдыхаю между попытками',
               'fallen':'упал, выполнение навыка остановлено','blocked':'остановился из-за блокировки'}.get(state.get('mode'))
        return facts + (' Сейчас '+phase+'.' if phase else '')
    if any(w in lower for w in ('налей', 'напит', 'кофе', 'заказ')):
        return 'Физический навык приготовления и наливания пока не подключён. Могу поговорить или подсказать, что есть в мире.'
    if any(w in lower for w in ('карт', 'район', 'где', 'куда')):
        return 'В мире есть спортивный, сервисный и промышленный районы. Три района расположены вдоль главной улицы: сначала спортивный, затем сервисный и промышленный. В спортзале есть роботы, а в промышленном районе — склад.'
    if any(w in lower for w in ('умеешь', 'сделай', 'иди', 'возьми')):
        return 'Сейчас я могу общаться. Физические действия требуют отдельного доступного контроллера; я не буду обещать выполненное действие без подтверждения мира.'
    if any(w in lower for w in ('привет', 'здравств')):
        return PERSONAS[npc].greeting
    return 'Я пока работаю в локальном режиме простых реплик. Могу рассказать о районах и доступных возможностях мира.'


class Focus:
    """Continuous visible head/forward focus, dwell and loss hysteresis; no audio start."""
    def __init__(self, dwell=1., grace=.5):
        self.dwell = dwell
        self.grace = grace
        self.candidate = None
        self.since = 0.
        self.selected = None
        self.last_seen = -math.inf

    def update(self, candidate, now):
        if self.selected is not None and now-self.last_seen > self.grace:
            self.selected = self.candidate = None
            self.since = now
        if candidate != self.candidate:
            self.candidate, self.since = candidate, now
        if candidate is not None:
            if self.selected == candidate:
                self.last_seen = now
            elif self.selected is None and now - self.since >= self.dwell:
                self.selected, self.last_seen = candidate, now
        if now - self.last_seen > self.grace:
            self.selected = None
        return self.selected
