"""Prepare the published DeepRobotics Lite3 geometry on CPU, preserving inertias."""
from pathlib import Path
import hashlib,json,shutil,subprocess,urllib.request
import xml.etree.ElementTree as ET
from .prepare_npc_policies import ROOT

ZOO_REVISION='7dd30bdc7806898950b354260655d5a7f0ce844e'
ZOO='https://raw.githubusercontent.com/fan-ziqi/rl_sar_zoo/'+ZOO_REVISION+'/lite3_description/'
MESHES=[f'{leg}_{part}.STL' for leg in ('fl','fr','hl','hr') for part in ('hip','thigh','shank','shank_collision')]+['torso.STL']


def prepare_lite3():
    folder=ROOT/'lite3';folder.mkdir(parents=True,exist_ok=True)
    manifest_path=folder/'robot_assets.json'
    if manifest_path.exists() and (folder/'robot.xml').exists():
        existing=json.loads(manifest_path.read_text())
        if existing.get('revision')==ZOO_REVISION and all((folder/p).exists() for p in existing.get('files',{})):
            return existing
    cached=Path.home()/'.cache/g1-world/research/rl_sar_zoo'
    try:cached_valid=subprocess.check_output(['git','-C',str(cached),'rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()==ZOO_REVISION
    except (OSError,subprocess.CalledProcessError):cached_valid=False
    files={}
    for name in ['urdf/lite3.urdf',*[f'meshes/{n}' for n in MESHES]]:
        destination=folder/name;destination.parent.mkdir(parents=True,exist_ok=True)
        source=cached/'lite3_description'/name
        if not destination.exists():
            if cached_valid and source.is_file():shutil.copy2(source,destination)
            else:
                with urllib.request.urlopen(ZOO+name,timeout=20) as response:data=response.read(16*1024*1024+1)
                if len(data)>16*1024*1024 or data.startswith(b'version https://git-lfs'):raise ValueError('Unexpected robot asset '+name)
                destination.write_bytes(data)
        files[name]=dict(url=ZOO+name,sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    import mujoco,yaml
    root=ET.parse(folder/'urdf/lite3.urdf').getroot()
    for mesh in root.findall('.//mesh'):mesh.set('filename',str(folder/'meshes'/Path(mesh.get('filename')).name))
    options=ET.SubElement(root,'mujoco')
    ET.SubElement(options,'compiler',meshdir=str(folder/'meshes'),strippath='false',discardvisual='false',fusestatic='false',balanceinertia='false')
    spec=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'));spec.compile()
    out=ET.fromstring(spec.to_xml());body=out.find('worldbody/body');body.set('pos','0 0 .43')
    ET.SubElement(body,'freejoint',name='floating_base_joint')
    for section in out.findall('actuator'):out.remove(section)
    act=ET.SubElement(out,'actuator');base=__import__('yaml').safe_load((folder/'base.yaml').read_text())['lite3']
    for name in base['joint_names']:ET.SubElement(act,'motor',name=name,joint=name,gear='1',ctrlrange='-30 30',ctrllimited='true')
    for mesh in out.findall('asset/mesh'):
        if mesh.get('file'):mesh.set('file',str(folder/'meshes'/Path(mesh.get('file')).name))
    ET.ElementTree(out).write(folder/'robot.xml')
    mujoco.MjModel.from_xml_path(str(folder/'robot.xml'))
    result=dict(repository='https://github.com/fan-ziqi/rl_sar_zoo',revision=ZOO_REVISION,mujoco=mujoco.__version__,files=files,generated_mjcf_sha256=hashlib.sha256((folder/'robot.xml').read_bytes()).hexdigest())
    manifest_path.write_text(json.dumps(result,indent=2));return result
