"""Assemble a local kinematic G1 + the stock five-finger Inspire hand URDFs."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .inspire_retarget import MOUNTS


def attach_inspire_hands(root,sorter='/home/al/xr_teleoperate'):
    """Attach the same named URDF hands to either kinematic or dynamic G1 XML."""
    for side in ['left','right']:
        parent=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        rubber=parent.find(f"body[@name='{side}_rubber_hand']")
        if rubber is not None:parent.remove(rubber)
        for geom in list(parent.findall('geom')):
            if geom.get('mesh')==side+'_rubber_hand':parent.remove(geom)
        path=Path(sorter)/'assets/inspire_hand'/f'inspire_hand_{side}.urdf'
        spec=mujoco.MjSpec.from_file(str(path));spec.compiler.fusestatic=False
        spec.compile();hand=ET.fromstring(spec.to_xml())
        for mesh in hand.find('asset'):
            if 'file' in mesh.attrib:
                mesh.set('file',str((path.parent/'meshes'/mesh.get('file')).resolve()))
            root.find('asset').append(mesh)
        hand_root=hand.find('worldbody/body')
        # The URDF contains colored axis markers for debugging, not hand parts.
        for body in hand_root.iter('body'):
            for geom in list(body.findall('geom')):
                if geom.get('type')!='mesh' and geom.get('mesh') is None:
                    body.remove(geom)
        hand_root.set('pos','0.0415 0 0')
        quat=Rotation.from_matrix(MOUNTS[side]).as_quat()[[3,0,1,2]]
        hand_root.set('quat',' '.join(map(str,quat)))
        parent.append(hand_root)


def build_model(output,sorter='/home/al/xr_teleoperate'):
    from general_motion_retargeting.params import ROBOT_XML_DICT
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    base=Path(ROBOT_XML_DICT['unitree_g1']).resolve()
    root=ET.parse(base).getroot()
    root.set('model','g1_inspire_fullbody_kinematic')
    from .robot_contract import align_arm_xml_limits
    align_arm_xml_limits(root)
    root.find('compiler').set('meshdir',str(base.parent/'meshes'))
    attach_inspire_hands(root,sorter)
    ET.indent(root)
    ET.ElementTree(root).write(output,encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(output))
    if model.nq!=60:raise ValueError(f'Expected free root + 29 body + 24 finger qpos, got {model.nq}')
    return model
