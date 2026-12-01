"""Pinned OmniXtreme assets for optional simulation-only motion tracking."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,time,urllib.request
ROOT=Path.home()/'.cache/g1-world/omnixtreme'
MANIFEST=json.loads(Path(__file__).with_name('omnixtreme_files.json').read_text())
FILES={r['path']:r for r in MANIFEST['files']}


def verify(name):
    p=ROOT/name
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=FILES[name]['sha256']:
        raise ValueError('OmniXtreme missing/hash mismatch: '+name+'; run python -m handshake.prepare_omnixtreme')
    return p


def fetch(name):
    try:return verify(name)
    except ValueError:pass
    row=FILES[name];p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(row['url'],timeout=30) as r:b=r.read()
            if hashlib.sha256(b).hexdigest()!=row['sha256']:raise ValueError('OmniXtreme hash mismatch: '+name)
            tmp=p.with_suffix(p.suffix+'.partial');tmp.write_bytes(b);tmp.replace(p);return p
        except OSError:
            if attempt==2:raise
            time.sleep(1)


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,FILES))
    print(f'OmniXtreme prepared and verified: {ROOT}')
if __name__=='__main__':main()
