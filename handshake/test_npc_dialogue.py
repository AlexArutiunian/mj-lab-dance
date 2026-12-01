from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from .npc_dialogue import Conversation, Focus
from .npc_cloud import Budget, CloudBrain, RESERVE, load_key
from .npc_voice_server import App, LocalBackend, handler_for, local_url
from .npc_world_link import encode, decode
from http.server import ThreadingHTTPServer


def test_one_session_generation_fencing_and_deadline():
    now = [0.]
    c = Conversation(lambda: now[0])
    session = c.begin('walker_blue')
    with pytest.raises(ValueError):
        c.begin('walker_amber')
    generation, npc, messages = c.prepare(session, 'Привет')
    c.interrupt(session)
    assert not c.complete(session, generation, messages, 'устаревший ответ')
    assert c.history == []
    now[0] = 31
    c.expire()
    assert c.session is None
    with pytest.raises(ValueError):
        c.prepare(session, 'ещё')


def test_pending_work_does_not_count_as_idle_but_hard_deadline_applies():
    now = [0.]
    c = Conversation(lambda: now[0])
    session = c.begin('walker_blue')
    c.prepare(session, 'Вопрос')
    now[0] = 45
    c.expire()
    assert c.session == session
    now[0] = 181
    c.expire()
    assert c.session is None


def test_focus_dwell_occlusion_hysteresis_and_no_instant_switch():
    f = Focus()
    assert f.update('blue', 0) is None
    assert f.update('blue', .99) is None
    assert f.update(None, 1) is None
    assert f.update('blue', 1.1) is None
    assert f.update('blue', 2.2) == 'blue'
    assert f.update('amber', 2.3) == 'blue'
    assert f.update('amber', 2.8) is None
    assert f.update('amber', 3.4) is None
    assert f.update('amber', 3.9) == 'amber'
    assert f.update('amber', 20.) is None  # Resume after a paused world requires dwell again.


def test_concurrent_budget_reservation_unknown_failure_and_no_monthly_reset(tmp_path):
    path = tmp_path/'ledger.sqlite'
    budget = Budget(path)
    def attempt(_):
        try:
            return budget.reserve()
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=12) as pool:
        ids = list(pool.map(attempt, range(100)))
    assert sum(i is not None for i in ids) == 1
    assert budget.summary()['unknown_calls'] == 1
    assert Budget(path).summary()['reserved_or_spent_usd'] == RESERVE/1e9
    call = next(i for i in ids if i)
    cost = budget.settle(call, {'input_tokens': 100, 'output_tokens': 200})
    assert cost == .00011
    assert budget.settle(call, {'input_tokens': 999, 'output_tokens': 999}) == cost
    with sqlite3.connect(path) as db:
        db.execute('UPDATE calls SET held=?,created=0', (17_000_000_000,))
    with pytest.raises(ValueError):
        Budget(path).reserve()


def test_key_file_is_parsed_not_executed_and_public_backend_is_refused(tmp_path):
    keyfile = tmp_path/'external.env'
    marker = tmp_path/'should-not-exist'
    keyfile.write_text(f'cd "$(touch {marker})"\nkey_brain="test-private-key"\n')
    assert load_key(keyfile) == 'test-private-key'
    assert not marker.exists()
    for url in ('https://api.openai.com', 'http://8.8.8.8', 'http://example.org', 'http://user:pass@127.0.0.1'):
        with pytest.raises(ValueError):
            local_url(url)
    assert local_url('http://127.0.0.1:8092') == 'http://127.0.0.1:8092'


def test_ipc_authentication_ttl_and_nonfinite():
    key = b'x'*32
    raw = encode(key, {'stamp': 12., 'focus': 'walker_blue'})
    assert decode(key, raw, 12.1)['focus'] == 'walker_blue'
    for value, stamp in ((raw, 13), (raw[:-1]+b'!', 12.1)):
        with pytest.raises(ValueError):
            decode(key, value, stamp)
    with pytest.raises(ValueError):
        encode(key, {'stamp': float('nan')})


def test_cancel_during_inference_cannot_commit_or_speak():
    entered, finish = threading.Event(), threading.Event()
    class Backend(LocalBackend):
        def reply(self, npc, messages):
            entered.set()
            assert finish.wait(2)
            return 'старый ответ'
        def speak(self, text):
            raise AssertionError('Cancelled answer must not be synthesized')
    app = App(Backend())
    session = app.conversation.begin('walker_blue')
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(app.respond, session, 'привет')
        assert entered.wait(1)
        app.conversation.end(session)
        finish.set()
        with pytest.raises(ValueError):
            result.result()
    assert not app.conversation.history


def test_http_offline_default_no_network_and_origin_protection():
    app = App()
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(app))
    server.expected_host = f'127.0.0.1:{server.server_port}'
    origin = 'http://'+server.expected_host
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def post(path, body, request_origin=origin):
        request = Request(origin+path, json.dumps(body).encode(), headers={'Origin': request_origin, 'Content-Type': 'application/json'})
        with urlopen(request, timeout=2) as response:
            return json.load(response)
    try:
        with urlopen(origin+'/api/state') as response:
            state = json.load(response)
        assert state['mode'] == 'local' and not state['cloud_available']
        with pytest.raises(HTTPError) as error:
            post('/api/talk', {'npc': 'walker_blue'}, 'https://other.invalid')
        assert error.value.code == 403
        session = post('/api/talk', {'npc': 'walker_blue'})['session']
        answer = post('/api/text', {'session': session, 'text': 'Налей кофе'})
        assert 'не подключён' in answer['answer'] and answer['audio'] is None
        post('/api/end', {'session': session})
        with pytest.raises(HTTPError):
            post('/api/talk', {'npc': 'walker_blue', 'mode': 'cloud'})
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_cloud_unknown_usage_locks_later_calls_without_retries(tmp_path, monkeypatch):
    from . import npc_cloud
    keyfile = tmp_path/'external.env'
    keyfile.write_text('key_brain=test-private-key\n')
    brain = CloudBrain(keyfile, tmp_path/'budget.sqlite')
    attempts = []
    def fail(*args, **kwargs):
        attempts.append(1)
        raise TimeoutError('simulated unavailable provider')
    monkeypatch.setattr(npc_cloud, 'urlopen', fail)
    with pytest.raises(TimeoutError):
        brain.reply('walker_blue', [{'role': 'user', 'content': 'Привет'}])
    with pytest.raises(ValueError):
        brain.reply('walker_blue', [{'role': 'user', 'content': 'Ещё'}])
    assert len(attempts) == 1 and brain.budget.summary()['unknown_calls'] == 1


def test_real_loopback_world_lease_closes_when_world_disappears(monkeypatch):
    import time
    from . import npc_world_link as link
    monkeypatch.setattr(link, 'ipc_key', lambda: b't'*32)
    world = link.WorldLink(port=0, brain_port=0)
    brain = link.BrainLink(port=0, world_port=world.socket.getsockname()[1])
    world.brain_port = brain.socket.getsockname()[1]
    world.focus.dwell = 0
    conversation = Conversation()
    brain.start(conversation)
    try:
        end = time.monotonic()+2
        while not brain.can_talk('walker_blue') and time.monotonic()<end:
            world.tick('walker_blue', ['walker_blue'])
            time.sleep(.01)
        assert brain.can_talk('walker_blue')
        session = conversation.begin('walker_blue')
        command = None
        while not command and time.monotonic()<end:
            _, command = world.tick('walker_blue', ['walker_blue'])
            time.sleep(.01)
        assert command['npc'] == 'walker_blue' and command['state'] == 'LISTENING'
        assert conversation.session == session
        # Looking at the app's RECORD button must not drop the selected NPC.
        world.focus.grace = 0
        until = time.monotonic()+.25
        while time.monotonic()<until:
            world.tick(None, ['walker_blue'])
            time.sleep(.01)
        assert brain.snapshot()['focus'] is None
        assert conversation.session == session
        # Stop physics heartbeats: a paused/disconnected world must close talk.
        end = time.monotonic()+2
        while conversation.session and time.monotonic()<end:
            time.sleep(.02)
        assert conversation.session is None
    finally:
        brain.close()
        world.close()


def test_automatic_capture_has_bounded_lease_for_thirty_second_utterance():
    now=[0.]
    c=Conversation(lambda:now[0]);token=c.begin('walker_blue')
    c.interrupt(token,capturing=True)
    now[0]=31.;c.expire()
    assert c.session==token
    now[0]=36.;c.expire()
    assert c.session is None
