"""Local NPC voice workbench; standard library only, no paid providers.

python -m handshake.npc_voice_server --port 8791
"""
import argparse
import base64
import array
import io
import math
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import URLError

from .npc_dialogue import Conversation, PERSONAS, offline_reply

PAGE = Path(__file__).with_name('npc_voice.html')
WORLD_TALKERS = frozenset(('walker_blue', 'walker_amber'))


class TalkUnavailable(ValueError):
    """User-facing local interaction failure; never includes credentials or model errors."""


def explain_talk_unavailable(world, npc, observer):
    view = world.snapshot(observer)
    if npc not in view.get('npc_ids',WORLD_TALKERS):
        return 'Этот персонаж не выбран в мире. Игроки с ПК — живые люди, а не NPC. Посмотрите на персонажа с пометкой NPC.'
    if not view.get('connected'):
        return 'Нет свежей связи с миром NPC. Проверьте, что мир запущен и не находится на паузе.'
    if npc not in view.get('eligible', []):
        return 'Подойдите к NPC ближе 3 м. Между вами не должно быть стены, прилавка или другого препятствия.'
    return 'Посмотрите на NPC в игровом окне около 1 секунды, затем нажмите NPC TALK в Quest или E → Начать разговор на ПК.'


def local_url(value):
    """Only explicitly configured local inference, never OpenAI or a paid proxy."""
    parsed = urlsplit(value)
    try:
        ip = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        raise ValueError('Inference URL must use a numeric local IP') from None
    local = ip.is_loopback or (ip.version == 4 and any(ip in ipaddress.ip_network(n) for n in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
    if parsed.scheme != 'http' or not local or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Only local HTTP inference URLs are supported')
    return value.rstrip('/')


def audible_pcm(wav):
    """Normalize quiet PCM speech, with a peak ceiling and bounded amplification."""
    with wave.open(io.BytesIO(wav), 'rb') as source:
        params = source.getparams()
        if params.sampwidth != 2 or params.nchannels not in (1, 2):
            raise ValueError('Expected PCM16 speech')
        samples = array.array('h', source.readframes(params.nframes))
    if sys.byteorder != 'little':
        samples.byteswap()
    if not samples:
        raise ValueError('Empty speech')
    rms = math.sqrt(sum(x*x for x in samples)/len(samples))
    peak = max(abs(x) for x in samples)
    gain = min(4., 32768 * 10**(-18/20)/max(rms, 1), 29204/max(peak, 1))
    if gain <= 1:
        return wav
    samples = array.array('h', (round(x*gain) for x in samples))
    if sys.byteorder != 'little':
        samples.byteswap()
    output = io.BytesIO()
    with wave.open(output, 'wb') as target:
        target.setparams(params)
        target.writeframes(samples.tobytes())
    return output.getvalue()


class LocalBackend:
    def __init__(self, voice=None, llm=None, model=None):
        self.voice = local_url(voice) if voice else None
        self.llm = local_url(llm) if llm else None
        self.model = model
        self.http = build_opener(ProxyHandler({}))

    def request(self, url, data, content_type='application/json'):
        request = Request(url, data=data, headers={'Content-Type': content_type})
        with self.http.open(request, timeout=25) as response:
            data = response.read(8 * 1024 * 1024 + 1)
            if len(data) > 8 * 1024 * 1024:
                raise ValueError('Inference response too large')
            return data

    def transcribe(self, audio, suffix):
        if not self.voice:
            raise ValueError('STT не подключён; используйте текст')
        boundary = secrets.token_hex(16)
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="speech.{suffix}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + audio + f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\nru\r\n--{boundary}--\r\n'.encode())
        result = json.loads(self.request(self.voice + '/v1/audio/transcriptions', body, 'multipart/form-data; boundary=' + boundary))
        return result['text']

    def reply(self, npc, messages):
        from .npc_identity import capability_answer
        factual = capability_answer(PERSONAS[npc], messages[-1]['content'])
        if factual is not None:
            return factual
        if not self.llm:
            return offline_reply(npc, messages[-1]['content'])
        persona = PERSONAS[npc]
        from .npc_identity import system_prompt
        prompt = system_prompt(persona)
        body = {'messages': [{'role': 'system', 'content': prompt}] + messages,
                'max_tokens': 220, 'temperature': .6, 'stream': False,
                'chat_template_kwargs': {'enable_thinking': False}}
        if self.model:
            body['model'] = self.model
        result = json.loads(self.request(self.llm + '/v1/chat/completions', json.dumps(body).encode()))
        answer = result['choices'][0]['message']['content']
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 4000:
            raise ValueError('Пустой или слишком длинный ответ LLM')
        # Do not expose hidden reasoning from a nonconforming local template.
        if '<think>' in answer:
            answer = answer.split('</think>')[-1] if '</think>' in answer else ''
        return answer.strip() or offline_reply(npc, messages[-1]['content'])

    def speak(self, text):
        if not self.voice:
            return None
        body = {'text': text, 'spans': [{'text': text, 'lang': 'ru', 'newline_count': 0}]}
        return audible_pcm(self.request(self.voice + '/v1/audio/speech', json.dumps(body).encode()))


class App:
    def __init__(self, backend=None, world=None, cloud=None):
        self.backend = backend or LocalBackend()
        self.conversation = Conversation()
        self.worker = threading.BoundedSemaphore(1)
        self.world = world
        self.cloud = cloud
        self.mode = 'local'

    def greeting(self, session, speak=True):
        c=self.conversation
        with c.lock:
            c.require(session)
            if c.state=='WAITING':
                raise TalkUnavailable('NPC ещё завершает движение.')
            npc=c.npc
            generation=c.generation
        greeting=PERSONAS[npc].greeting
        audio=None;warning=None
        if speak:
            try:audio=self.backend.speak(greeting)
            except (URLError,TimeoutError,ValueError,OSError):
                warning='Синтез речи недоступен; приветствие доступно текстом'
        with c.lock:
            c.require(session)
            if generation!=c.generation:raise ValueError('Приветствие отменено')
            if audio:
                from .npc_gestures import speech_features
                c.speech=speech_features(audio)
        return {'session':session,'greeting':greeting,'generation':generation,
                'audio':base64.b64encode(audio).decode() if audio else None,'warning':warning}

    def respond(self, session, text=None, audio=None, suffix='webm', expected_generation=None):
        if expected_generation is None:
            if not self.worker.acquire(blocking=False):
                raise ValueError('Предыдущая реплика ещё обрабатывается')
        else:
            deadline = time.monotonic()+30
            while True:
                with self.conversation.lock:
                    self.conversation.require(session)
                    if self.conversation.generation != expected_generation:
                        raise ValueError('Реплика отменена')
                if self.worker.acquire(timeout=.1):
                    break
                if time.monotonic() >= deadline:
                    raise ValueError('Предыдущая реплика ещё обрабатывается')
        try:
            with self.conversation.lock:
                self.conversation.require(session)
                if self.conversation.state=='WAITING':
                    raise ValueError('NPC ещё завершает движение')
                if expected_generation is not None and self.conversation.generation != expected_generation:
                    raise ValueError('Реплика отменена')
                self.conversation.interrupt(session)
                initial = self.conversation.generation
            if audio is not None:
                text = self.backend.transcribe(audio, suffix)
            with self.conversation.lock:
                self.conversation.require(session)
                if self.conversation.generation != initial:
                    raise ValueError('Реплика отменена')
                generation, npc, messages = self.conversation.prepare(session, text)
            warning = None
            try:
                answer = (self.cloud if self.mode == 'cloud' else self.backend).reply(npc, messages)
            except (URLError, TimeoutError, ValueError, KeyError) as error:
                answer = offline_reply(npc, text)
                warning = 'Модель недоступна; ответ из локального FAQ'
            with self.conversation.lock:
                self.conversation.require(session)
                if generation != self.conversation.generation:
                    raise ValueError('Реплика отменена')
            wav = None
            try:
                wav = self.backend.speak(answer)
            except (URLError, TimeoutError, ValueError):
                warning = 'Синтез речи недоступен; ответ доступен текстом'
            if not self.conversation.complete(session, generation, messages, answer):
                raise ValueError('Реплика отменена')
            if wav:
                from .npc_gestures import speech_features
                try:
                    features = speech_features(wav)
                except (ValueError, EOFError):
                    features = None
                with self.conversation.lock:
                    if self.conversation.session == session and self.conversation.generation == generation:
                        self.conversation.speech = features
            return {'text': text, 'answer': answer, 'generation': generation,
                    'audio': base64.b64encode(wav).decode() if wav else None, 'warning': warning}
        finally:
            self.worker.release()


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # No transcripts, session credentials or recordings in logs.

        def send(self, code, body, content_type='application/json'):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; media-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def trusted_host(self):
            # Prevent DNS rebinding and cross-origin control of the local microphone service.
            return self.headers.get('Host') == self.server.expected_host

        def do_GET(self):
            if not self.trusted_host():
                return self.send(403, {'error': 'Invalid host'})
            if self.path == '/':
                return self.send(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
            if self.path == '/api/state':
                c = app.conversation
                with c.lock:
                    c.expire()
                    observer=self.headers.get('X-Observer','quest')
                    return self.send(200, {'state': c.state, 'busy': c.session is not None,
                        'protocol_version':2,'desktop_observers':True,
                        'waiting':c.state=='WAITING',
                        'own_session':bool(c.session and getattr(c,'observer','quest')==observer),
                        'conversation_npc':c.npc if c.session and getattr(c,'observer','quest')==observer else None,
                        'cloud_available': app.cloud is not None, 'mode': app.mode,
                        'budget': app.cloud.budget.summary() if app.cloud else None,
                        'stt': bool(app.backend.voice), 'llm': bool(app.backend.llm),
                        'world': app.world.snapshot(observer) if app.world else None,
                        'personas': {key: {'name': p.name, 'role': p.role, 'greeting': p.greeting} for key, p in PERSONAS.copy().items() if app.world is None or key in app.world.snapshot(observer).get('npc_ids',WORLD_TALKERS)}})
            self.send(404, {'error': 'Not found'})

        def do_POST(self):
            origin = self.headers.get('Origin')
            if not self.trusted_host() or origin != 'http://' + self.server.expected_host:
                return self.send(403, {'error': 'Same-origin request required'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 2 * 1024 * 1024:
                    return self.send(413, {'error': 'Запрос должен быть не больше 2 MiB'})
                self.connection.settimeout(10)
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError('Неполный запрос')
                if self.path == '/api/audio':
                    session = self.headers.get('X-Session', '')
                    suffix = self.headers.get('X-Audio-Format', 'webm')
                    if suffix not in ('webm', 'ogg', 'wav', 'mp4'):
                        raise ValueError('Неподдерживаемый формат аудио')
                    expected = self.headers.get('X-Reply-Generation')
                    expected = int(expected) if expected is not None else None
                    return self.send(200, app.respond(session, audio=raw, suffix=suffix, expected_generation=expected))
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError('Expected JSON object')
                c = app.conversation
                if self.path == '/api/talk':
                    npc = body.get('npc')
                    observer=body.get('observer','quest')
                    if observer not in ('quest','player_1','player_2','player_3','player_4'):
                        raise ValueError('Unknown observer')
                    if body.get('require_world') and app.world is None:
                        raise ValueError('Native talk requires live world validation')
                    mode = body.get('mode', 'local')
                    if mode not in ('local', 'cloud') or (mode == 'cloud' and app.cloud is None):
                        raise ValueError('Requested brain unavailable')
                    if app.world and not app.world.can_talk(npc,observer):
                        raise TalkUnavailable(explain_talk_unavailable(app.world,npc,observer))
                    if body.get('stop_before_talk'):
                        detail=app.world.snapshot(observer).get('interaction',{}).get(npc,{}) if app.world else {}
                        if not detail:
                            raise TalkUnavailable('Нужен новый запуск мира для остановки NPC перед разговором.')
                        if detail.get('state')=='unsupported':
                            raise TalkUnavailable(detail.get('reason','Безопасная остановка этого NPC пока не подключена.'))
                    with c.lock:
                        if c.session:
                            raise TalkUnavailable('Другой разговор уже идёт. Завершите его перед новым TALK.')
                        session = c.begin(npc)
                        c.observer=observer
                        app.mode = mode
                    if body.get('stop_before_talk'):
                        with c.lock:c.state='WAITING';c.updated=c.clock()
                        return self.send(200, {'session':session,'pending':True})
                    return self.send(200, app.greeting(session,body.get('speak_greeting',False)))
                if self.path == '/api/greeting':
                    return self.send(200,app.greeting(body.get('session')))
                if self.path == '/api/end':
                    c.end(body.get('session'))
                    return self.send(200, {'ok': True})
                if self.path == '/api/interrupt':
                    with c.lock:
                        if type(body.get('capturing',False)) is not bool:
                            raise ValueError('Expected capturing boolean')
                        c.interrupt(body.get('session'),capturing=body.get('capturing',False))
                        generation = c.generation
                    return self.send(200, {'ok': True, 'generation': generation})
                if self.path == '/api/playback':
                    if type(body.get('playing')) is not bool:
                        raise ValueError('Expected playback boolean')
                    c.set_playback(body.get('session'), body.get('generation'), body['playing'])
                    return self.send(200, {'ok': True})
                if self.path == '/api/text':
                    return self.send(200, app.respond(body.get('session'), text=body.get('text')))
                self.send(404, {'error': 'Not found'})
            except TalkUnavailable as error:
                self.send(400, {'error': str(error)})
            except (ValueError, KeyError, TypeError):
                self.send(400, {'error': 'Запрос отклонён: проверьте разговор, текст и доступность NPC'})
            except (URLError, TimeoutError, OSError):
                self.send(503, {'error': 'Локальный голосовой сервис недоступен; попробуйте текст'})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--voice-url', help='Existing Whisper/Supertonic worker, e.g. http://127.0.0.1:18092')
    parser.add_argument('--llm-url', help='Existing local OpenAI-compatible server, e.g. http://127.0.0.1:18089')
    parser.add_argument('--model')
    parser.add_argument('--world', action='store_true', help='Require authenticated live-world focus')
    parser.add_argument('--ipc-bind',default='127.0.0.1')
    parser.add_argument('--world-host',default='127.0.0.1')
    parser.add_argument('--world-port',type=int,default=10093)
    parser.add_argument('--ipc-wall-clock',action='store_true',help='Cross-host IPC uses synchronized Unix time')
    parser.add_argument('--enable-cloud', action='store_true', help='Offer explicit text-only API mode; default remains local')
    parser.add_argument('--key-file', help='External key file, only read when cloud explicitly enabled')
    parser.add_argument('--budget-db', default=str(Path.home()/'.local/state/g1-npc/budget.sqlite3'))
    args = parser.parse_args()
    world = None
    if args.world:
        from .npc_world_link import BrainLink
        world = BrainLink(bind=args.ipc_bind,world_host=args.world_host,world_port=args.world_port,wall_clock=args.ipc_wall_clock)
    cloud = None
    if args.enable_cloud:
        if not args.key_file:
            parser.error('--enable-cloud requires --key-file')
        from .npc_cloud import CloudBrain
        cloud = CloudBrain(args.key_file, args.budget_db)
    app = App(LocalBackend(args.voice_url, args.llm_url, args.model), world, cloud)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(app))
    server.expected_host = f'127.0.0.1:{server.server_port}'
    print(f'NPC dialogue: http://{server.expected_host} — default local; API option {bool(cloud)}', flush=True)
    if world:
        world.start(app.conversation)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if world:
            world.close()


if __name__ == '__main__':
    main()
