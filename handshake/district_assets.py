"""Fetch CC0 source models and convert glTF visuals to MuJoCo with explicit collision proxies.

No asset binaries enter the repository. glTF +Y-up becomes MuJoCo +Z-up.
Frames use separate jamb/header collisions so a convex hull cannot seal a doorway.
"""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request
import xml.etree.ElementTree as ET
import numpy as np

SLUGS = ('bar-counter','bar-stool','dining-table','dining-chair','train-wagon',
         '1970s-sedan','revolving-door','entrance-turnstile','sliding-door',
         'door','saloon-doors','workbench','industrial-control-panel','electrical-cabinet','home-gym')
ROOT = Path.home()/'.cache/g1-world/external'
ASSET_REVISION = 2


def numbers(x):return ' '.join(f'{v:.8g}' for v in x)


def box(body,name,pos,size,mass=1):
    return ET.SubElement(body,'geom',name=name,type='box',pos=numbers(pos),size=numbers(size),
                         mass=str(mass),group='3',contype='1',conaffinity='15',friction='0.8 .005 .0001')


def convert(slug,root=ROOT):
    import trimesh
    source=root/(slug+'.glb');out=root/'mjcf'/slug;out.mkdir(parents=True,exist_ok=True)
    scene=trimesh.load(source,force='scene')
    xml=ET.Element('mujoco',model=slug);ET.SubElement(xml,'compiler',angle='radian')
    custom=ET.SubElement(xml,'custom');ET.SubElement(custom,'numeric',name='g1_collision_revision',data=str(ASSET_REVISION))
    assets=ET.SubElement(xml,'asset');world=ET.SubElement(xml,'worldbody')
    base=ET.SubElement(world,'body',name='base');groups={}
    rotation=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    def moving(group,pivot,kind='hinge',axis=(0,0,1),limits=None,damping=1):
        body=ET.SubElement(base,'body',name=group,pos=numbers(pivot))
        kw=dict(name=group+'_joint',type=kind,axis=numbers(axis),damping=str(damping),armature='.02')
        if limits:kw.update(limited='true',range=numbers(limits))
        ET.SubElement(body,'joint',**kw);groups[group]=(body,np.array(pivot));return body
    if slug=='door':moving('leaf',[-.44,0,0],limits=(-1.8,1.8),damping=1)
    if slug=='sliding-door':moving('slide',[0,0,0],'slide',(1,0,0),(0,.46),damping=10)
    if slug=='revolving-door':moving('wings',[0,0,0],damping=3)
    if slug=='entrance-turnstile':moving('gate',[-.318,0,0],limits=(-1.6,1.6),damping=2)
    if slug=='saloon-doors':
        moving('left',[-.7,0,0],limits=(-1.5,1.5),damping=.8)
        moving('right',[.7,0,0],limits=(-1.5,1.5),damping=.8)
    if slug=='workbench':moving('drawer',[0,0,0],'slide',(0,-1,0),(0,.35),damping=8)
    if slug=='train-wagon':
        moving('door_l',[0,0,0],'slide',(0,1,0),(0,2.1),damping=20)
        moving('door_r',[0,0,0],'slide',(0,1,0),(0,2.1),damping=20)
    if groups:
        # Connected frames and leaves overlap at their bearings. Exclude only
        # those assembly pairs, retaining contacts with robot and other objects.
        contact=ET.SubElement(xml,'contact')
        for group in groups:ET.SubElement(contact,'exclude',body1='base',body2=group)
    bounds=[];door_vertices=[]
    for index,node in enumerate(scene.graph.nodes_geometry):
        transform,geometry=scene.graph[node];mesh=scene.geometry[geometry].copy();mesh.apply_transform(transform)
        mesh.vertices=np.asarray(mesh.vertices)@rotation.T
        bounds.append(mesh.bounds.copy());group=None
        if slug=='door' and node.startswith('door_leaf'):group='leaf'
        if slug=='sliding-door' and ('_slide' in node):group='slide'
        if slug=='revolving-door' and 'wings' in node:group='wings'
        if slug=='entrance-turnstile' and '_gate' in node:group='gate'
        if slug=='saloon-doors':
            if 'doors_left' in node:group='left'
            elif 'doors_right' in node:group='right'
        if slug=='workbench' and '_drawer' in node:group='drawer'
        if slug=='train-wagon':
            if 'sliding_door_l' in node:group='door_l'
            elif 'sliding_door_r' in node:group='door_r'
        parent,pivot=groups.get(group,(base,np.zeros(3)))
        mesh.vertices-=pivot
        if slug=="door" and group=="leaf":door_vertices.append(np.asarray(mesh.vertices).copy())
        name=f'part_{index}';mesh_path=out/(name+'.obj')
        mesh_path.write_text(trimesh.exchange.obj.export_obj(mesh,include_texture=False))
        ET.SubElement(assets,'mesh',name=name,file=str(mesh_path),inertia='shell')
        material=getattr(mesh.visual,'material',None);image=getattr(material,'baseColorTexture',None)
        factor=getattr(material,'baseColorFactor',None)
        rgba=np.array([.7,.7,.7,1]) if factor is None else np.asarray(factor,dtype=float)/255
        kw={}
        if image is not None:
            image=image.copy();image.thumbnail((1024,1024));image.save(out/(name+'.png'))
            ET.SubElement(assets,'texture',name=name+'_tex',type='2d',file=str(out/(name+'.png')))
            ET.SubElement(assets,'material',name=name+'_mat',texture=name+'_tex',rgba=numbers(rgba),specular='.25',shininess='.25')
            kw['material']=name+'_mat'
        else:kw['rgba']=numbers(rgba)
        ET.SubElement(parent,'geom',name=name,type='mesh',mesh=name,contype='0',conaffinity='0',group='1',mass='0',**kw)
    all_bounds=np.array(bounds);lo=all_bounds[:,0].min(0);hi=all_bounds[:,1].max(0)
    # Metric dimensions are taken from actual transformed glTF geometry.
    if slug=='door':
        for x in [-.472,.472]:box(base,f'jamb{x}',[x,0,1.02],[.03,.055,1.02])
        box(base,'header',[0,0,2.04],[.5,.055,.03]);box(groups['leaf'][0],'leaf_collision',[.435,0,1],[.435,.028,.99],8)
        add_door_handles(groups['leaf'][0],np.concatenate(door_vertices))
    elif slug=='sliding-door':
        for x in [-.53,.53]:box(base,f'jamb{x}',[x,0,1.12],[.03,.06,1.12])
        box(base,'header',[0,0,2.23],[.56,.06,.03]);box(base,'fixed_panel',[.23,.03,1.12],[.22,.012,1.005])
        box(groups['slide'][0],'sliding_panel',[-.215,-.03,1.12],[.225,.012,1.005],8)
    elif slug=='entrance-turnstile':
        box(base,'pedestal',[-.386,0,.52],[.135,.125,.52],20)
        box(groups['gate'][0],'gate_collision',[.419,0,.6],[.419,.018,.315],4)
    elif slug=='revolving-door':
        for k in range(4):
            angle=k*np.pi/2;g=box(groups['wings'][0],f'wing{k}',[.335*np.cos(angle),.335*np.sin(angle),1.21],[.335,.016,1.08],3)
            g.set('euler',f'0 0 {angle}')
        # Curved fixed drum, open at front/back. Segment proxies preserve the passage.
        for side in [0,np.pi]:
            for k,angle in enumerate(np.linspace(-.68,.68,10)+side):
                g=box(base,f'drum{side}_{k}',[.98*np.cos(angle),.98*np.sin(angle),1.2],[.025,.075,1.1])
                g.set('euler',f'0 0 {angle}')
    elif slug=='saloon-doors':
        for x in [-.8,.8]:box(base,f'jamb{x}',[x,0,1.3],[.06,.07,1.3])
        box(base,'header',[0,0,2.55],[.86,.07,.05])
        box(groups['left'][0],'left_collision',[.344,0,1.15],[.344,.02,.6],3)
        box(groups['right'][0],'right_collision',[-.344,0,1.15],[.344,.02,.6],3)
    elif slug=='train-wagon':
        box(base,'floor',[0,0,1.15],[1.45,4.6,.08],100)
        for x in [-1.46,1.46]:
            for y in [-3.15,3.15]:box(base,f'wall{x}_{y}',[x,y,2.3],[.06,1.4,1.1],30)
        for y in [-4.6,4.6]:box(base,f'end{y}',[0,y,2.3],[1.46,.06,1.1],30)
        for g,(body,_) in groups.items():
            # Bounds of the source moving visual, not a whole-wagon convex hull.
            points=[]
            for geom in body.findall('geom'):
                mesh=trimesh.load(out/(geom.get('mesh')+'.obj'),force='mesh');points.append(mesh.bounds)
            a=np.array(points);lower=a[:,0].min(0);upper=a[:,1].max(0)
            box(body,g+'_collision',(lower+upper)/2,np.maximum((upper-lower)/2,.018),25)
    elif slug=='workbench':
        box(base,'top',[0,0,.86],[.75,.375,.04],20)
        for x in [-.67,.67]:
            for y in [-.29,.29]:box(base,f'leg{x}_{y}',[x,y,.42],[.035,.035,.42],3)
        box(groups['drawer'][0],'drawer_collision',[.35,0,.775],[.235,.27,.048],2)
    elif slug=='home-gym':
        add_gym_collisions(base,scene,rotation)
    elif slug=='bar-counter':box(base,'counter_collision',[0,0,.615],[.78,.33,.615],60)
    else:
        box(base,'collision',(lo+hi)/2,np.maximum((hi-lo)/2,.01),20)
    path=out/'model.xml';ET.indent(xml);ET.ElementTree(xml).write(path,encoding='unicode')
    return path


def add_door_handles(leaf,vertices):
    """Capsule contact geometry from the pinned source lever's protruding vertices.

    The source decorative mesh includes both levers, but a slab proxy does not.
    Keep actual visible lever depth and height instead of a handle-sized box.
    """
    for side,name in [(-1,'front'),(1,'back')]:
        selected=vertices[(side*vertices[:,1]>.05)&(vertices[:,0]>.6)&(vertices[:,2]>.7)&(vertices[:,2]<1.4)]
        if len(selected)<10:raise ValueError('Source door handle geometry changed')
        lo=selected.min(0);hi=selected.max(0);radius=float(np.clip((hi[2]-lo[2])/2,.008,.012))
        depth=side*(np.max(side*selected[:,1])-radius*.75);height=(lo[2]+hi[2])/2;stem=hi[0]-radius
        for part,start,end in [('lever',[lo[0]+radius,depth,height],[stem,depth,height]),('stem',[stem,side*.025,height],[stem,depth,height])]:
            ET.SubElement(leaf,'geom',name=f'handle_{name}_{part}',type='capsule',fromto=numbers([*start,*end]),size=str(radius),mass='.035',
                          group='3',contype='1',conaffinity='15',friction='1.1 .005 .0001')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--convert-only',action='store_true');args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);provenance=[]
    pins_path=Path(__file__).with_name('district_sources.json')
    pins={x['slug']:x['sha256'] for x in json.loads(pins_path.read_text())['grab3d']} if pins_path.exists() else {}
    for slug in SLUGS:
        source=ROOT/(slug+'.source.json');glb=ROOT/(slug+'.glb')
        if not args.convert_only:
            with urllib.request.urlopen(f'https://grab3d.com/api/v1/models/{slug}.json',timeout=45) as r:meta=json.load(r)
            meta=meta.get('model',meta)
            if meta.get('license')!='CC0-1.0':raise ValueError(f'Unexpected license: {slug}')
            item=next(f for f in meta['files'] if f['format']=='glb' and f['variant']=='full')
            if not glb.exists():
                with urllib.request.urlopen(item['url'],timeout=60) as r:glb.write_bytes(r.read())
            meta['sha256']=hashlib.sha256(glb.read_bytes()).hexdigest();source.write_text(json.dumps(meta,indent=2))
        meta=json.loads(source.read_text())
        if hashlib.sha256(glb.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError(f'Hash mismatch: {slug}')
        if slug in pins and meta['sha256']!=pins[slug]:raise ValueError(f'Upstream asset changed: {slug}; review source before updating pin')
        path=convert(slug);provenance.append(dict(slug=slug,sha256=meta['sha256'],page=meta['page'],license=meta['license'],origin=meta.get('origin')))
        print('Converted',path,flush=True)
    (ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2))




def add_gym_collisions(base,scene,rotation):
    """Disconnected source components -> small boxes, never a whole-room hull."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    count=0
    for node in scene.graph.nodes_geometry:
        transform,key=scene.graph[node];mesh=scene.geometry[key].copy();mesh.apply_transform(transform)
        faces=mesh.faces;rows=np.r_[faces[:,0],faces[:,1],faces[:,2]];cols=np.r_[faces[:,1],faces[:,2],faces[:,0]]
        graph=coo_matrix((np.ones(len(rows),np.uint8),(rows,cols)),shape=(len(mesh.vertices),len(mesh.vertices))).tocsr()
        n,labels=connected_components(graph,directed=False);vertices=mesh.vertices@rotation.T
        for i in range(n):
            pts=vertices[labels==i];lo=pts.min(0);hi=pts.max(0);extent=hi-lo
            if lo[2]>2.5 or hi[2]<.22:continue  # no source ceiling or raised floor
            if np.prod(extent)<.0015:continue
            box(base,'equipment_'+str(count),(lo+hi)/2,np.maximum(extent/2,.006),1);count+=1

if __name__=='__main__':main()
