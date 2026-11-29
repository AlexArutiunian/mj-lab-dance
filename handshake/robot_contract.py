"""Use the physical G1 arm limits when body IK receives externally solved arms."""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ARM_NAMES=[side+'_'+joint+'_joint' for side in ['left','right'] for joint in
           ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']]
PHYSICAL_XML=Path('/home/al/Github/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml')


@lru_cache
def physical_arm_limits():
    root=ET.parse(PHYSICAL_XML).getroot()
    return {name:tuple(map(float,root.find(f".//joint[@name='{name}']").get('range').split())) for name in ARM_NAMES}


def align_arm_model_limits(model):
    for name,limits in physical_arm_limits().items():model.joint(name).range[:]=limits


def align_arm_xml_limits(root):
    for name,limits in physical_arm_limits().items():
        joint=root.find(f".//joint[@name='{name}']")
        joint.set('range',' '.join(map(str,limits)))
