"""Shared metric placements used by both MuJoCo and the Leaflet map."""
EXTRA_HOUSES = ((0,22), (2,38), (1,66))
VENUES = {
    'warehouse': dict(title='Склад и сортировка', center=(-14,119), half=(6,11), openings=((119,3),)),
    'restaurant': dict(title='Кафе и бар', center=(-14,4), half=(6,6), openings=((4,1.35),)),
    'entrance_hall': dict(title='Входной зал', center=(-14,27), half=(6,9), openings=((21,2.5),(27,1.7),(33,3.3))),
    'gym': dict(title='Спортзал и ринг', center=(-14,-12), half=(6,6), openings=((-12,3),)),
    'dance_studio': dict(title='Танцевальная студия', center=(-14,94), half=(6,6), openings=((94,3),)),
    'workshop': dict(title='Мастерская', center=(-14,48), half=(6,6), openings=((48,2.1),)),
}
FREIGHT = (-16,76)
CAR_PARKS = ((-3.8,12),(-3.8,40),(-3.8,57))


def original_house_offset(scene_path):
    """Same source entrance frame used to place the original house in MuJoCo."""
    import json
    from pathlib import Path
    import xml.etree.ElementTree as ET
    path=Path(scene_path)
    metadata=json.loads(path.with_name(path.stem.removesuffix('_ceiling')+'_metadata.json').read_text())
    root=ET.parse(path).getroot()
    for name,info in metadata['objects'].items():
        if info.get('category')=='Doorway' and info.get('room_id')==1:
            body=root.find(f'worldbody/body[@name="{name}"]')
            if body is not None:return float(body.get('pos','0 0 0').split()[0])
    return 0.
