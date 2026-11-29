"""Readable MuJoCo ground/sky and world-origin markers; no contact changes."""
import xml.etree.ElementTree as ET


def floor_and_sky(xml):
    root=ET.fromstring(xml)
    for section in root.findall('asset'):
        for texture in list(section.findall('texture')):
            if texture.get('type')=='skybox':section.remove(texture)
    asset=root.find('asset')
    if asset is None:asset=ET.SubElement(root,'asset')
    ET.SubElement(asset,'texture',name='teleop_sky',type='skybox',builtin='gradient',
                  rgb1='.15 .25 .40',rgb2='.75 .85 .95',width='512',height='3072')
    ET.SubElement(asset,'texture',name='teleop_grid',type='2d',builtin='checker',
                  rgb1='.18 .23 .27',rgb2='.34 .41 .45',width='512',height='512')
    ET.SubElement(asset,'material',name='teleop_floor',texture='teleop_grid',
                  texrepeat='1 1',texuniform='true',reflectance='0')
    world=root.find('worldbody')
    for section in root.findall('worldbody'):
        for geom in section.findall('geom'):
            if geom.get('type')=='plane':
                geom.set('material','teleop_floor');geom.set('rgba','1 1 1 1')
    for axis,end,color in [('x','.5 0 .008','1 .25 .15 1'),('y','0 .5 .008','.15 .85 .35 1')]:
        ET.SubElement(world,'geom',name='teleop_origin_'+axis,type='capsule',
                      fromto='0 0 .008 '+end,size='.006',rgba=color,contype='0',conaffinity='0',group='2')
    return ET.tostring(root,encoding='unicode')
