"""Pinned Kenney Factory Kit 3.0 CC0 subset, no private sorter assets."""
from pathlib import Path
import hashlib,json,urllib.request,zipfile
import xml.etree.ElementTree as ET
import numpy as np

ROOT=Path.home()/'.cache/g1-world/warehouse'
URL='https://opengameart.org/sites/default/files/kenney_factory-kit_3.0.zip'
PAGE='https://kenney.nl/assets/factory-kit'
SHA256='7e31fb2308e90304672bd15cd18fa9d9f02c03731a8cbc57a8e3e1c181dfb0a7'
SLUGS=('conveyor-long-sides','box-small','box-large','machine-window','screen-panel-small','hopper-square','scanner-high')


def prepare():
    import trimesh
    ROOT.mkdir(parents=True,exist_ok=True);archive=ROOT/'factory-kit.zip'
    if not archive.exists():
        with urllib.request.urlopen(URL,timeout=30) as response:data=response.read(12*1024*1024)
        if hashlib.sha256(data).hexdigest()!=SHA256:raise ValueError('Factory Kit archive hash mismatch')
        archive.write_bytes(data)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=SHA256:raise ValueError('Factory Kit archive changed')
    rotation=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    manifest=dict(page=PAGE,download=URL,license='CC0-1.0',archive_sha256=SHA256,assets={})
    with zipfile.ZipFile(archive) as source:
        (ROOT/'License.txt').write_bytes(source.read('License.txt'))
        palette=ROOT/'colormap.png';palette.write_bytes(source.read('Models/GLB format/Textures/colormap.png'))
        for slug in SLUGS:
            glb=ROOT/(slug+'.glb');glb.write_bytes(source.read('Models/GLB format/'+slug+'.glb'))
            scene=trimesh.load(glb,force='scene');folder=ROOT/'mjcf'/slug;folder.mkdir(parents=True,exist_ok=True)
            root=ET.Element('mujoco',model=slug);ET.SubElement(root,'compiler',angle='radian')
            assets=ET.SubElement(root,'asset');ET.SubElement(assets,'texture',name='palette',type='2d',file=str(palette))
            ET.SubElement(assets,'material',name='palette',texture='palette',specular='.15',shininess='.1')
            body=ET.SubElement(ET.SubElement(root,'worldbody'),'body',name='base')
            bounds=[];triangles=0
            for i,node in enumerate(scene.graph.nodes_geometry):
                transform,key=scene.graph[node];mesh=scene.geometry[key].copy();mesh.apply_transform(transform)
                mesh.vertices=np.asarray(mesh.vertices)@rotation.T;bounds.append(mesh.bounds);triangles+=len(mesh.faces)
                path=folder/f'mesh{i}.obj';path.write_text(trimesh.exchange.obj.export_obj(mesh,include_texture=True,return_texture=False))
                ET.SubElement(assets,'mesh',name=f'mesh{i}',file=str(path),inertia='shell')
                ET.SubElement(body,'geom',name=f'visual{i}',type='mesh',mesh=f'mesh{i}',material='palette',mass='0',group='1',contype='0',conaffinity='0')
            ET.indent(root);ET.ElementTree(root).write(folder/'model.xml',encoding='unicode')
            bounds=np.asarray(bounds);manifest['assets'][slug]=dict(sha256=hashlib.sha256(glb.read_bytes()).hexdigest(),triangles=triangles,bounds=[bounds[:,0].min(0).tolist(),bounds[:,1].max(0).tolist()])
    (ROOT/'provenance.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
    return manifest
if __name__=='__main__':prepare()
