"""Explicit opt-in Responses backend. Key stays in a separate file; no dotenv execution."""
import json
import os
from pathlib import Path
import sqlite3
import time
from urllib.request import Request, urlopen

from .npc_dialogue import PERSONAS

MODEL = 'gpt-6-luna'
NANO = 1_000_000_000
RESERVE = 20_000_000  # $0.02 conservative reservation for one bounded text call.


def load_key(path):
    keys = []
    for line in Path(path).read_text().splitlines():
        name, sep, value = line.strip().removeprefix('export ').partition('=')
        if sep and name.strip() in ('OPENAI_API_KEY', 'key_brain'):
            value = value.strip().strip('\"\'')
            if value and '\n' not in value and '\r' not in value:
                keys.append(value)
    if len(set(keys)) != 1:
        raise ValueError('Expected exactly one API key in external key file')
    return keys[0]


class Budget:
    """Lifetime cap and daily cap survive restarts; unknown calls keep their reserve."""
    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        os.chmod(self.path, 0o600)
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, created REAL NOT NULL, held INTEGER NOT NULL, status TEXT NOT NULL)')

    def reserve(self):
        if self.path.with_suffix(self.path.suffix+'.remote').exists():
            raise ValueError('NPC billing authority moved to the remote server; run cloud requests there')
        with sqlite3.connect(self.path, timeout=3) as db:
            db.execute('BEGIN IMMEDIATE')
            total = db.execute('SELECT COALESCE(SUM(held),0) FROM calls').fetchone()[0]
            if db.execute("SELECT COUNT(*) FROM calls WHERE status='reserved'").fetchone()[0]:
                raise ValueError('Previous API call has unknown usage; cloud is locked')
            day = db.execute('SELECT COALESCE(SUM(held),0) FROM calls WHERE created>?', (time.time()-86400,)).fetchone()[0]
            if total + RESERVE > 17*NANO or day + RESERVE > NANO//4:
                raise ValueError('NPC API budget exhausted')
            return db.execute('INSERT INTO calls(created,held,status) VALUES(?,?,?)', (time.time(), RESERVE, 'reserved')).lastrowid

    def settle(self, call_id, usage):
        # Standard non-cached pricing: input $0.10/M, output $0.50/M.
        # Count all output including reasoning. No discount assumed for cache.
        input_tokens, output_tokens = usage['input_tokens'], usage['output_tokens']
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
            raise ValueError('Invalid usage; reservation retained')
        cost = input_tokens*100 + output_tokens*500
        if cost > RESERVE:
            raise ValueError('Usage exceeds reservation; cloud must remain disabled')
        with sqlite3.connect(self.path) as db:
            row = db.execute('SELECT held,status FROM calls WHERE id=?', (call_id,)).fetchone()
            if row is None:
                raise ValueError('Unknown reservation')
            if row[1] == 'settled':
                return row[0]/NANO
            db.execute('UPDATE calls SET held=?, status=? WHERE id=?', (cost, 'settled', call_id))
        return cost/NANO

    def summary(self):
        with sqlite3.connect(self.path) as db:
            total, pending = db.execute("SELECT COALESCE(SUM(held),0), COALESCE(SUM(status='reserved'),0) FROM calls").fetchone()
        return {'reserved_or_spent_usd': total/NANO, 'unknown_calls': pending,
                'lifetime_stop_usd': 17, 'daily_stop_usd': .25, 'platform_limit': 'NOT_VERIFIED'}


class CloudBrain:
    def __init__(self, key_file, budget_path, max_tokens=220):
        self.key = load_key(key_file)
        self.budget = Budget(budget_path)
        self.max_tokens = max_tokens
        if not 16 <= max_tokens <= 220:
            raise ValueError('Output bound must be 16..220 tokens')
        self.last_usage = None

    def reply(self, npc, messages):
        persona = PERSONAS[npc]
        instructions = (f'Ты {persona.name}, {persona.role} в мире роботов G1. Отвечай по-русски кратко, не более трёх предложений. '
                        'В мире есть спортивный, сервисный и промышленный районы, кафе и склад. '
                        'Ты можешь только общаться; наливание, заказы и управление физикой не подключены. '
                        'Не утверждай, что выполнил действие, не придумывай наличие, цены или память о прошлых сессиях.')
        body = {'model': MODEL, 'instructions': instructions, 'input': messages,
                'max_output_tokens': self.max_tokens, 'reasoning': {'effort': 'none'}, 'store': False}
        data = json.dumps(body).encode()
        if len(data) > 16000:
            raise ValueError('Context exceeds cloud request bound')
        reservation = self.budget.reserve()
        request = Request('https://api.openai.com/v1/responses', data=data,
                          headers={'Authorization': 'Bearer '+self.key, 'Content-Type': 'application/json'})
        # No retries. Any HTTP/network/unknown-usage failure retains the full reserve.
        with urlopen(request, timeout=25) as response:
            raw = response.read(256*1024+1)
            if len(raw) > 256*1024:
                raise ValueError('Response too large')
            result = json.loads(raw)
        cost = self.budget.settle(reservation, result['usage'])
        self.last_usage = {'model': MODEL, 'usage': result['usage'], 'estimated_cost_usd': cost}
        texts = [part['text'] for item in result.get('output', []) if item.get('type') == 'message'
                 for part in item.get('content', []) if part.get('type') == 'output_text']
        answer = '\n'.join(texts).strip()
        if not answer or len(answer) > 4000:
            raise ValueError('Invalid cloud answer')
        return answer


def main():
    import argparse
    parser = argparse.ArgumentParser(description='One explicitly requested bounded NPC API smoke; no audio upload')
    parser.add_argument('--key-file', required=True)
    parser.add_argument('--budget-db', default=str(Path.home()/'.local/state/g1-npc/budget.sqlite3'))
    args = parser.parse_args()
    brain = CloudBrain(args.key_file, args.budget_db, max_tokens=80)
    try:
        answer = brain.reply('walker_blue', [{'role': 'user', 'content': 'Привет! Представься одним предложением и скажи, можешь ли ты физически налить кофе.'}])
    except Exception:
        print(json.dumps({'status': 'FAILED', 'budget': brain.budget.summary(), 'detail': 'No retry; reservation retained. Secrets omitted.'}))
        raise SystemExit(1) from None
    print(json.dumps({'status': 'PASS', 'answer': answer, **brain.last_usage, 'budget': brain.budget.summary()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
