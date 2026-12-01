"""Download only the pinned Microduck legs model and two CPU ONNX policies."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,time,urllib.request,xml.etree.ElementTree as ET

ROOT=Path.home()/'.cache/g1-world/microduck'
REVISION='efedf47f4d4ae52d17ad2e108a5b8795d41537a3'
BASE=f'https://huggingface.co/spaces/pollen-robotics/microduck-simulator/resolve/{REVISION}/'
EXPECTED=json.loads(Path(__file__).with_name('microduck_files.json').read_text())['files']
MODEL='app/public/robot/mjlab/robot_allcollisions.xml'
POLICIES={'walk':'app/public/policies/BEST_alpha_walking.onnx','sitstand':'app/public/policies/BEST_alpha_sitstand.onnx'}


def fetch(name):
    p=ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
    wanted=EXPECTED[name]["sha256"]
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==wanted:return p
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE+name,timeout=25) as r:data=r.read()
            if hashlib.sha256(data).hexdigest()!=wanted:raise ValueError('Pinned Microduck hash mismatch: '+name)
            temporary=p.with_suffix(p.suffix+'.partial');temporary.write_bytes(data);temporary.replace(p)
            return p
        except OSError:
            if attempt==2:raise
            time.sleep(1)


def main():
    # Existing unpinned exploratory files are replaced once with pinned bytes.
    source=fetch(MODEL);root=ET.parse(source).getroot()
    meshes=['app/public/robot/mjlab/meshes/'+m.get('file') for m in root.findall('asset/mesh')]
    files=[MODEL,*POLICIES.values(),'LICENSE','README.md',
           'app/src/game/constants.js','app/src/game/game.js',*meshes]
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,files))
    records={name:dict(sha256=hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),bytes=(ROOT/name).stat().st_size) for name in files}
    manifest=dict(source='https://huggingface.co/spaces/pollen-robotics/microduck-simulator',revision=REVISION,
        code_and_weights_license='Apache-2.0 (Space LICENSE)',
        mesh_license='CC-BY-NC-SA-4.0, Pollen Robotics; microduck_rl LICENSE-MODELS.md',
        model_license_url='https://github.com/pollen-robotics/microduck_rl/blob/develop/LICENSE-MODELS.md',
        source_contract='Published Space legs simulator, ideal XML PD; not the newer BAM runtime.',files=records)
    (ROOT/'provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Microduck: {len(records)} pinned files, {sum(r["bytes"] for r in records.values())} bytes; {ROOT}')
if __name__=='__main__':main()
