"""Fetch small pinned policy bundles. No training or GPU initialization."""
from pathlib import Path
import hashlib,json,urllib.request

ROOT=Path.home()/'.cache/g1-world/npc-policies'
POLICY_SHA256={
 'b2':'d4aeb84894acda40f64feadaaad25d2be2ed3b8593b695b148e28673dff21e44',
 'go2w':'eda0c490dfc75428fb6706d50924ebe2a91fca40ef21fae8747565699c81a2ac',
 'lite3':'c49c3ee560e0c39fe1f38e0bab02c833d7212d1be055fde75196c063bf9c1b8b',
 'h1':'44a0fbceb81f3877833ae9a398d039bea1759cb0d3c8188181013885f70589eb',
 'go2':'9f14cb95e74ac9e5e30954da0fc0c33eaa41e337852ebed19fcee869279ade0b',
 'go2_backflip':'01ed2b209cea10ad002aed462407cf864602326d52811a3ddd82da784cca1f32',
 'go2_him':'d9945f85a39944aaf241a67f7d2b25a15326a0222d0e503aeb05a7f188430509',
}
SOURCES={
 'lite3':('fan-ziqi/rl_sar','376d42c9b128f963ab08579762d5a216a976ce39',{
  'policy.pt':'policy/lite3/himloco/policy_6_11.pt',
  'config.yaml':'policy/lite3/himloco/config.yaml',
  'base.yaml':'policy/lite3/base.yaml',
  'LICENSE':'LICENSE'}),
 'go2_backflip':('Robot-Nav/GO2_backflip','954aa61ceb62c515689677f44a21e32109f6b62d',{
  'policy.onnx':'model_6000_actor.onnx',
  'source.xml':'mujoco/go2/go2_isaac.xml'}),
 'h1':('unitreerobotics/unitree_rl_gym','276801e46c5d433564f24658bac64f254b7d2d4b',{
  'policy.pt':'deploy/pre_train/h1/motion.pt',
  'config.yaml':'deploy/deploy_mujoco/configs/h1.yaml',
  'robot.xml':'resources/robots/h1/h1.xml',
  'LICENSE':'LICENSE'}),
 'go2':('fan-ziqi/rl_sar','376d42c9b128f963ab08579762d5a216a976ce39',{
  'policy.pt':'policy/go2/robot_lab/policy.pt',
  'config.yaml':'policy/go2/robot_lab/config.yaml',
  'base.yaml':'policy/go2/base.yaml',
  'LICENSE':'LICENSE'}),
 'go2_him':('fan-ziqi/rl_sar','376d42c9b128f963ab08579762d5a216a976ce39',{
  'policy.pt':'policy/go2/himloco/himloco.pt',
  'config.yaml':'policy/go2/himloco/config.yaml',
  'base.yaml':'policy/go2/base.yaml',
  'LICENSE':'LICENSE'}),
}

for _kind in ('b2','go2w'):
    SOURCES[_kind]=('fan-ziqi/rl_sar','376d42c9b128f963ab08579762d5a216a976ce39',{
        'policy.pt':f'policy/{_kind}/robot_lab/policy.pt',
        'config.yaml':f'policy/{_kind}/robot_lab/config.yaml',
        'base.yaml':f'policy/{_kind}/base.yaml', 'LICENSE':'LICENSE'})

def prepare():
    manifest={}
    try:previous=json.loads((ROOT/'provenance.json').read_text())
    except (OSError,ValueError):previous={}
    for name,(repo,revision,files) in SOURCES.items():
        folder=ROOT/name;folder.mkdir(parents=True,exist_ok=True);entries={}
        for target,path in files.items():
            url=f'https://raw.githubusercontent.com/{repo}/{revision}/{path}';destination=folder/target
            old=previous.get(name,{}).get('files',{}).get(target,{})
            bad_policy=target in ('policy.pt','policy.onnx') and destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest()!=POLICY_SHA256[name]
            if not destination.exists() or old.get('url')!=url or bad_policy:
                with urllib.request.urlopen(url,timeout=20) as response:data=response.read(8*1024*1024+1)
                if len(data)>8*1024*1024:raise ValueError('Unexpectedly large policy bundle file')
                if data.startswith(b'version https://git-lfs'):raise ValueError('Unresolved LFS pointer: '+url)
                temporary=destination.with_suffix('.download');temporary.write_bytes(data);temporary.replace(destination)
            if target in ('policy.pt','policy.onnx') and hashlib.sha256(destination.read_bytes()).hexdigest()!=POLICY_SHA256[name]:raise ValueError('Policy hash mismatch: '+name)
            entries[target]=dict(url=url,sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),bytes=destination.stat().st_size)
        manifest[name]=dict(repository='https://github.com/'+repo,revision=revision,files=entries)
        print(name,'ready',sum(v['bytes'] for v in entries.values()),'bytes',flush=True)
    from .npc_robot_assets import prepare_lite3
    prepare_lite3()
    (ROOT/'provenance.json').write_text(json.dumps(manifest,indent=2))
    return manifest

if __name__=='__main__':prepare()
