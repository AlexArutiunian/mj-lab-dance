"""One explicitly invoked, bounded GPT-Live voice test; never runs on app startup.

Uses synthetic local TTS input, not a human microphone. Project key stays here.
"""
import argparse
import base64
from collections import Counter
import io
import json
import math
from pathlib import Path
import sqlite3
import threading
import time
import wave
from decimal import Decimal, ROUND_CEILING

from .npc_cloud import Budget, load_key, RESERVE, NANO
from .npc_voice_server import LocalBackend


def settle_live(budget, reservation, seconds):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Invalid final Live usage; reserve retained')
    cost = int((Decimal(str(seconds))*Decimal(50_000_000)/Decimal(60)).to_integral_value(rounding=ROUND_CEILING))
    if cost > RESERVE:
        raise ValueError('Final Live usage exceeds reservation')
    with sqlite3.connect(budget.path) as db:
        row = db.execute('SELECT held,status FROM calls WHERE id=?', (reservation,)).fetchone()
        if row is None:
            raise ValueError('Unknown reservation')
        if row[1] == 'settled':
            return row[0]/NANO
        db.execute("UPDATE calls SET held=?, status='settled' WHERE id=?", (cost, reservation))
    return cost/NANO


def prepare_audio(voice_url):
    import numpy as np
    raw = LocalBackend(voice=voice_url).speak('Привет! Ты меня слышишь?')
    with wave.open(io.BytesIO(raw), 'rb') as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        if width != 2 or channels not in (1, 2):
            raise ValueError('Expected PCM16 synthetic speech')
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(float)
    samples = samples.reshape(-1, channels).mean(axis=1)
    count = round(len(samples)*16000/rate)
    if count > 5*16000:
        raise ValueError('Synthetic input longer than 5 seconds')
    converted = np.interp(np.arange(count)*rate/16000, np.arange(len(samples)), samples)
    return np.clip(converted, -32768, 32767).astype('<i2').tobytes()


def run_smoke(key, budget, pcm, seconds=12.):
    import websocket
    reservation = budget.reserve()
    report = {'model': 'gpt-live-1.1', 'synthetic_input': True, 'session_started': False,
              'session_closed': False, 'output_audio_bytes': 0, 'input_transcript': '',
              'output_transcript': '', 'estimated_cost_usd': None}
    ws = None
    sender = None
    stop = threading.Event()
    counts = Counter()
    output = bytearray()
    close_sent = False
    final_usage = None
    try:
        websocket.enableTrace(False)
        ws = websocket.create_connection('wss://api.openai.com/v1/live/sessions',
            header={'Authorization': 'Bearer '+key}, timeout=8, enable_multithread=True,
            suppress_origin=True)
        ws.settimeout(.2)
        ws.send(json.dumps({'type': 'session.start', 'event_id': 'npc_smoke_start', 'session': {
            'model': 'gpt-live-1.1', 'store': False,
            'instructions': 'Ты дружелюбный робот-консультант G1. Отвечай только по-русски одной короткой фразой. Услышав приветствие, скажи, что слышишь собеседника. Для этой проверки не обращайся к backend.',
            'audio': {'format': {'type': 'audio/pcm', 'rate': 16000}, 'output': {'voice': 'marin'}},
            'delegation': {'type': 'client'}}}, ensure_ascii=False))
        started = time.monotonic()
        deadline = started+seconds
        final_deadline = None
        def send_audio():
            offset = 0
            while not stop.is_set():
                chunk = pcm[offset:offset+1280] if offset < len(pcm) else bytes(1280)
                offset += len(chunk)
                if len(chunk) < 1280:
                    chunk += bytes(1280-len(chunk))
                try:
                    ws.send(json.dumps({'type': 'session.input_audio.append', 'audio': base64.b64encode(chunk).decode()}))
                except Exception:
                    stop.set()
                    return
                stop.wait(.04)
        while True:
            now = time.monotonic()
            if not close_sent and now >= deadline:
                stop.set()
                if sender:
                    sender.join(timeout=.5)
                ws.send(json.dumps({'type': 'session.close'}))
                close_sent = True
                final_deadline = time.monotonic()+5
            if close_sent and time.monotonic() >= final_deadline:
                report['error'] = 'Final close not confirmed; reservation retained'
                break
            try:
                raw = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue
            if not raw:
                report['error'] = 'Transport closed before final usage'
                break
            event = json.loads(raw)
            kind = event.get('type', '')
            counts[kind] += 1
            if kind == 'session.started':
                report['session_started'] = True
                sender = threading.Thread(target=send_audio, daemon=True)
                sender.start()
            elif kind == 'session.output_audio.delta':
                chunk = base64.b64decode(event['delta'], validate=True)
                if len(output)+len(chunk) > 16000*2*20:
                    raise ValueError('Output audio bound')
                output.extend(chunk)
            elif kind == 'session.input_transcript.delta':
                report['input_transcript'] += event.get('delta', '')
            elif kind == 'session.output_transcript.delta':
                report['output_transcript'] += event.get('delta', '')
            elif kind == 'session.closed':
                report['session_closed'] = True
                report['close_reason'] = event.get('reason')
                final_usage = event.get('usage', {})
                report['final_usage'] = final_usage
                report['estimated_cost_usd'] = settle_live(budget, reservation, final_usage.get('seconds'))
                break
            elif kind == 'error':
                # Never dump raw error objects, request headers or credentials.
                error = event.get('error', {})
                report['api_error_code'] = error.get('code')
                deadline = min(deadline, time.monotonic())
        report['wall_session_seconds'] = round(time.monotonic()-started, 3)
    except Exception as error:
        report['error_type'] = type(error).__name__
        code = getattr(error, 'status_code', None)
        if isinstance(code, int):
            report['http_status'] = code
            body = getattr(error, 'resp_body', None)
            try:
                api_error = json.loads(body or '{}').get('error', {})
                report['api_error_code'] = api_error.get('code')
                report['api_error_type'] = api_error.get('type')
            except (ValueError, TypeError):
                report['error_body_json'] = False
            if ws is None and 400 <= code < 500:
                # HTTP refused the Upgrade before any session.start was sent.
                # This is not an unknown billable Live session.
                with sqlite3.connect(budget.path) as db:
                    db.execute("UPDATE calls SET held=0,status='rejected_before_upgrade' WHERE id=? AND status='reserved'", (reservation,))
                report['estimated_cost_usd'] = 0.
    finally:
        stop.set()
        if sender:
            sender.join(timeout=.5)
        if ws:
            ws.close(timeout=1)
    report['events'] = dict(counts)
    report['output_audio_bytes'] = len(output)
    report['status'] = 'PASS' if report['session_started'] and report['session_closed'] and len(output) > 3200 and report['output_transcript'] else 'FAIL'
    report['budget'] = budget.summary()
    return report, bytes(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-file', required=True)
    parser.add_argument('--voice-url', default='http://127.0.0.1:18092')
    parser.add_argument('--budget-db', default=str(Path.home()/'.local/state/g1-npc/budget.sqlite3'))
    parser.add_argument('--out', type=Path, default=Path('handshake_runs/npc_live_smoke'))
    args = parser.parse_args()
    pcm = prepare_audio(args.voice_url)  # Prepare before opening any paid session.
    key = load_key(args.key_file)
    report, audio = run_smoke(key, Budget(args.budget_db), pcm)
    args.out.mkdir(parents=True, exist_ok=True)
    if audio:
        with wave.open(str(args.out/'synthetic_live_reply.wav'), 'wb') as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000); wav.writeframes(audio)
    (args.out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
