"""Reuse Unitree mesh assets; no new downloaded or invented robot geometry."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import mujoco
import numpy as np
from .crowd_layout import RESIDENTS,selected_residents

ROBOT=Path('/home/al/Github/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml')

def robot_root():
    root=ET.parse(ROBOT).getroot()
    meshdir=(ROBOT.parent/'../meshes/g1').resolve()
    root.find('compiler').set('meshdir',str(meshdir))
    for mesh in root.findall('asset/mesh'):mesh.set('file',str(meshdir/mesh.get('file')))
    return root

def add_residents(spec,residents=None):
    """Five physical free robots; performers are explicitly visual mocap rigs."""
    if residents is None:residents=selected_residents()
    for resident in residents:
        root=robot_root()
        if resident.role=='spar':
            config=json.loads((Path.home()/'.cache/g1-world/crowd/boxing.json').read_text())
            path=Path(config['robot_xml']);root=ET.parse(path).getroot();root.find('compiler').set('meshdir',str(path.parent/'assets'))
        world=root.find('worldbody')
        for extra_world in root.findall('worldbody')[1:]:root.remove(extra_world)
        for section in root.findall('asset'):
            for el in list(section):
                if el.tag=='texture' and el.get('type')=='skybox':section.remove(el)
        for child in list(world):
            if child.tag!='body':world.remove(child)
        for section in ['sensor','keyframe','contact','equality','tendon']:
            el=root.find(section)
            if el is not None:root.remove(el)
        moving=resident.role in ('walk','run','spar')
        if not moving:
            el=root.find('actuator')
            if el is not None:root.remove(el)
            # Flatten the hierarchy into mocap bodies. Per-body world transforms
            # are computed by MuJoCo FK, rather than handwritten limb angles.
            bodies=list(world.iter('body'));world.clear()
            for body in bodies:
                for el in list(body):
                    if el.tag!='geom' or el.get('group')!='1':body.remove(el)
                body.attrib.pop('childclass',None)
                body.set('mocap','true');body.set('pos','0 0 -10');body.set('quat','1 0 0 0')
                for geom in body.findall('geom'):
                    geom.set('contype','0');geom.set('conaffinity','0');geom.set('group','1');geom.set('mass','0')
                world.append(body)
        for body in world.iter('body'):
            for geom in body.findall('geom'):
                if geom.get('group')=='1' and 'torso_link' in geom.get('mesh',''):
                    geom.set('rgba',' '.join(map(str,resident.color)))
        child=mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
        frame=spec.worldbody.add_frame(name='npc_'+resident.name+'_frame',pos=[*resident.xy,0],
                                      quat=[np.cos(resident.yaw/2),0,0,np.sin(resident.yaw/2)])
        spec.attach(child,prefix='npc_'+resident.name+'_',frame=frame)
    metadata=[dict(name=r.name,role=r.role,xy=r.xy,physical=r.role in ('walk','run','spar')) for r in residents]
    from .microduck_npc import enabled
    if enabled():
        from .microduck_npc import attach
        metadata+=attach(spec)
    from .g1_moves_npc import enabled as moves_enabled
    if moves_enabled():
        from .g1_moves_npc import attach as attach_moves
        metadata+=attach_moves(spec)
    return metadata
