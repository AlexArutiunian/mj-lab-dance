"""Prepare selected pinned G1 Moves assets, never from the simulation loop."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,time,urllib.request
ROOT=Path.home()/'.cache/g1-world/g1-moves'
MANIFEST=json.loads(Path(__file__).with_name('g1_moves_files.json').read_text())
FILES={row['path']:row for row in MANIFEST['files']}


def verify(name):
    p=ROOT/name
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=FILES[name]['sha256']:
        raise ValueError('Missing/hash mismatch G1 Moves: '+name+'; run python -m handshake.prepare_g1_moves')
    return p


def fetch(name):
    try:return verify(name)
    except ValueError:pass
    row=FILES[name];p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(row['url'],timeout=30) as r:data=r.read()
            if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('G1 Moves download hash mismatch: '+name)
            tmp=p.with_suffix(p.suffix+'.partial');tmp.write_bytes(data);tmp.replace(p);return p
        except OSError:
            if attempt==2:raise
            time.sleep(1)


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,FILES))
    (ROOT/'provenance.json').write_text(json.dumps(MANIFEST,indent=2)+'\n')
    print(f'G1 Moves: {len(FILES)} pinned files in {ROOT}')
if __name__=='__main__':main()
