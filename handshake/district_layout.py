"""Single metric layout for three districts, scene assembly, NPCs and map."""
from math import pi,cos,sin

LAYOUT_ID='three-districts-v1'
WORLD_BOUNDS=(-30,-10,32,258)
NAVIGATION_BOUNDS=(-30,-12,34,260)
ROAD_START=-6
ROAD_END=250
DISTRICTS={
 'entertainment':dict(title='Развлекательный район',bounds=(-28,8,30,82),hub=(0,12),color='#557c60'),
 'services':dict(title='Торгово-сервисный район',bounds=(-28,82,30,166),hub=(0,88),color='#497c96'),
 'industry':dict(title='Промышленный район',bounds=(-28,174,30,252),hub=(0,180),color='#777b80'),
}
# Existing assets are authored in these frames. Runtime frames below relocate
# entire assemblies including doors, props, contacts and local signs.
SOURCE_VENUES={
 'restaurant':dict(title='Кафе и бар',center=(-14,4),half=(6,6),openings=((4,1.35),)),
 'entrance_hall':dict(title='Ресепшен и механизмы',center=(-14,27),half=(6,9),openings=((21,2.5),(27,1.7),(33,3.3))),
 'gym':dict(title='Спортзал и ринг',center=(-14,-12),half=(6,6),openings=((-12,3),)),
 'dance_studio':dict(title='Танцы и единоборства',center=(-14,94),half=(6,6),openings=((94,3),)),
 'workshop':dict(title='Мастерская',center=(-14,48),half=(6,6),openings=((48,2.1),)),
 'warehouse':dict(title='Склад и конвейер',center=(-14,119),half=(6,11),openings=((119,3),)),
}
PLACEMENTS={
 'gym':((16,22),pi,'entertainment'),
 'dance_studio':((-16,22),0.,'entertainment'),
 'restaurant':((16,91),pi,'services'),
 'entrance_hall':((-16,116),0.,'services'),
 'warehouse':((-16,192),0.,'industry'),
 'workshop':((16,192),pi,'industry'),
 'station':((16,228),pi,'industry'),
}
SOURCE_CENTERS={**{key:value['center'] for key,value in SOURCE_VENUES.items()},'station':(-16,76)}


def transform_point(key,point):
    origin=SOURCE_CENTERS[key];center,yaw,_=PLACEMENTS[key]
    x,y=point[:2];dx=x-origin[0];dy=y-origin[1]
    result=(center[0]+cos(yaw)*dx-sin(yaw)*dy,center[1]+sin(yaw)*dx+cos(yaw)*dy)
    return result+tuple(point[2:])


def source_point(key,point):
    center,yaw,_=PLACEMENTS[key];origin=SOURCE_CENTERS[key]
    dx=point[0]-center[0];dy=point[1]-center[1]
    return (origin[0]+cos(yaw)*dx+sin(yaw)*dy,origin[1]-sin(yaw)*dx+cos(yaw)*dy)+tuple(point[2:])


def venue_approach(key,opening=None):
    source=SOURCE_VENUES[key];sy=opening if opening is not None else source['center'][1]
    return transform_point(key,(source['center'][0]+source['half'][0]+1.5,sy))

VENUES={}
for _key,_source in SOURCE_VENUES.items():
    _center,_yaw,_district=PLACEMENTS[_key]
    _side=-1 if cos(_yaw)<0 else 1
    VENUES[_key]=dict(_source,center=_center,yaw=_yaw,district_id=_district,entrance_side=_side,
                      openings=tuple((transform_point(_key,(_source['center'][0]+_source['half'][0],y))[1],width) for y,width in _source['openings']))

# Stable house IDs and actual source file indexes. House 0 has a recessed
# west-facing entrance; the other two extra houses face +X before rotation. East-facing source fronts
# rotate -90 degrees to face the street from the eastern service block.
HOUSE_PLACEMENTS=(('house0',3,10.,118.,-pi/2),('district_house0',0,10.,124.,0.),
                  ('district_house2',2,13.242,140.,pi),('district_house1',1,25.781,160.,pi))
EXTRA_HOUSES=tuple((index,y) for _,index,_,y,_ in HOUSE_PLACEMENTS[1:])
FREIGHT=PLACEMENTS['station'][0]
CAR_PARKS=((-26,94),(26,176),(-26,216))
ACROBAT_CENTER=(16,46)
ACROBAT_HALF=(8,8)
ACROBAT_LANES=(('go2_stunt',(12.5,45.)),('go2_stunt_2',(18.5,45.)),
               ('go2_stunt_3',(12.5,51.)),('go2_stunt_4',(18.5,51.)))
ACROBAT_APPROACH=(6.5,46)
RESERVES={
 'martial_arts':dict(title='Зал единоборств',center=(-16,37),half=(6,6),district_id='entertainment'),
 'gym_acrobatics':dict(title='Акробатика OmniXtreme',center=(26.5,33),half=(5.5,5),district_id='entertainment'),
 'football_park':dict(title='Футбол и парк',center=(-16,58),half=(9,10),district_id='entertainment'),
 'skate_ice':dict(title='Скейт-парк и каток',center=(16,68),half=(14,14),district_id='entertainment'),
 'shop':dict(title='Магазин и консультант',center=(-16,91),half=(6,6),district_id='services'),
 'restaurant_reception':dict(title='Ресторан',center=(-16,145),half=(6,9),district_id='services'),
 'sorting_cells':dict(title='Сортировочные ячейки',center=(-16,228),half=(6,10),district_id='industry'),
}
NPC_ROUTES={
 'walker_blue':((-.9,12.),(-.9,65.)),
 'walker_amber':((.9,156.),(.9,88.)),
 'runner_green':((0.,18.),(0.,68.)),
 'b2_guard':((.9,216.),(.9,242.)),
 'go2w_courier':((-.9,90.),(-.9,152.)),
 'lite3_walker':((-.9,30.),(-.9,65.)),
 'h1_walker':((1.1,180.),(1.1,212.)),
 'go2_companion':((.9,144.),(.9,100.)),
 'go2_patrol':((-.9,178.),(-.9,210.)),
 'lite3_south':((-.9,30.),(-.9,65.)),
 'go2_north':((.9,212.),(.9,242.)),
}


def house_point(x,y,yaw,point):
    px,py=point[:2]
    return (x+cos(yaw)*px-sin(yaw)*py,y+sin(yaw)*px+cos(yaw)*py)+tuple(point[2:])


def district_for(y):
    for key,region in DISTRICTS.items():
        if region['bounds'][1]<=y<=region['bounds'][3]:return key
    return 'hub'


def original_house_offset(scene_path):
    import json
    import xml.etree.ElementTree as ET
    from pathlib import Path
    path=Path(scene_path)
    metadata=json.loads(path.with_name(path.stem.removesuffix('_ceiling')+'_metadata.json').read_text())
    root=ET.parse(path).getroot()
    for name,info in metadata['objects'].items():
        if info.get('category')=='Doorway' and info.get('room_id')==1:
            body=root.find(f'worldbody/body[@name="{name}"]')
            if body is not None:return float(body.get('pos','0 0 0').split()[0])
    return 0.
