"""GeoJSON directly from the shared metric district layout and source floors."""
from pathlib import Path
import json,os,xml.etree.ElementTree as ET
from .district_layout import (VENUES,DISTRICTS,RESERVES,HOUSE_PLACEMENTS,WORLD_BOUNDS,
 ROAD_START,ROAD_END,CAR_PARKS,ACROBAT_CENTER,ACROBAT_HALF,transform_point,original_house_offset,house_point)


def feature(geometry_type,coordinates,**properties):
    return dict(type='Feature',geometry=dict(type=geometry_type,coordinates=coordinates),properties=properties)


def rectangle(x0,y0,x1,y1,**properties):
    return feature('Polygon',[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]],**properties)


def build_features(scene_root=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train',district=True):
    scene_root=Path(scene_root);features=[]
    def point(x,y,**kw):features.append(feature('Point',[x,y],**kw))
    def source_rectangle(key,x0,y0,x1,y1,**kw):
        a=transform_point(key,(x0,y0));b=transform_point(key,(x1,y1))
        features.append(rectangle(min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1]),**kw))
    extent=WORLD_BOUNDS if district else (-8,-16,25,36)
    features.append(rectangle(*extent,kind='land'))
    if district:
        for key,z in DISTRICTS.items():features.append(rectangle(*z['bounds'],kind='district',id=key,name=z['title'],color=z['color']))
    features.append(rectangle(-2,ROAD_START if district else -16,2,ROAD_END if district else 33,kind='road',name='Главная улица'))
    for x0,x1 in ((-5.7,-2.3),(2.1,4.7)):features.append(rectangle(x0,ROAD_START if district else -16,x1,ROAD_END if district else 33,kind='sidewalk'))
    placements=HOUSE_PLACEMENTS if district else [('house0',3,5,original_house_offset(scene_root/'train_3_ceiling.xml'),-1.5707963267948966),('house1',3,5,original_house_offset(scene_root/'train_3_ceiling.xml')+18,-1.5707963267948966)]
    titles={'Kitchen':'Кухня','Bedroom':'Спальня','LivingRoom':'Гостиная','Bathroom':'Ванная'}
    for number,(prefix,index,x,y,yaw) in enumerate(placements,1):
        source=json.loads((scene_root/f'train_{index}.json').read_text());points=[]
        for room in source['rooms']:
            polygon=[list(house_point(x,y,yaw,(p['x'],p['z']))) for p in room['floorPolygon']];points+=polygon
            features.append(feature('Polygon',[polygon+[polygon[0]]],kind='room',house=number,name=titles.get(room.get('roomType'),room.get('roomType','Комната')),district_id='services'))
        center=[sum(p[k] for p in points)/len(points) for k in (0,1)]
        point(*center,kind='poi',id=prefix,name=f'Дом {number}',house=number,detail=f"{len(source['rooms'])} комн.",category='home',district_id='services',status='available')
        exterior={door['id'] for door in source.get('doors',[]) if 'exterior' in door.get('wall0','') or 'exterior' in door.get('wall1','')}
        meta=json.loads((scene_root/f'train_{index}_metadata.json').read_text());root=ET.parse(scene_root/f'train_{index}_ceiling.xml').getroot()
        for name,info in meta['objects'].items():
            if info.get('category')!='Doorway':continue
            body=root.find(f'worldbody/body[@name="{name}"]')
            if body is not None:
                pos=list(map(float,body.get('pos','0 0 0').split()));xy=house_point(x,y,yaw,pos)
                point(*xy[:2],kind='door',name='Дверь',house=number,district_id='services',exterior=info.get('object_id') in exterior,approach=[xy[0]-(1. if district else 1.5),xy[1]])
    if district:
        details=dict(restaurant='Бутылка и стакан',entrance_hall='Ресепшен и механизмы дверей',workshop='Верстаки и экспонат H2',gym='Физический ринг и тренировки',dance_studio='Танцующие G1',warehouse='Конвейер и посылки; сортировка выключена')
        for key,z in VENUES.items():
            x,y=z['center'];hx,hy=z['half'];region=z['district_id']
            features.append(rectangle(x-hx,y-hy,x+hx,y+hy,kind='venue',id=key,name=z['title'],district_id=region))
            point(x,y,kind='poi',id=key,name=z['title'],category=key,detail=details[key],district_id=region,status='available')
            for cy,width in z['openings']:
                face=x+z['entrance_side']*hx;point(face,cy,kind='door',name='Вход',width=width,district_id=region)
                features.append(rectangle(min(face,z['entrance_side']*4),cy-1,max(face,z['entrance_side']*4),cy+1,kind='path'))
        for key,z in RESERVES.items():
            x,y=z['center'];hx,hy=z['half'];features.append(rectangle(x-hx,y-hy,x+hx,y+hy,kind='planned',id=key,name=z['title'],district_id=z['district_id'],status='planned'))
        x,y=ACROBAT_CENTER;hx,hy=ACROBAT_HALF;features.append(rectangle(x-hx,y-hy,x+hx,y+hy,kind='venue',id='acrobatics',name='Акробатика',district_id='entertainment'))
        if os.environ.get('G1_EXTRA_NPCS','1')=='1':
            point(*transform_point('workshop',(-13,51)),kind='poi',id='h2_exhibit',name='Экспонат H2',category='workshop',detail='Статичная модель',district_id='industry',status='available')
            point(*ACROBAT_CENTER,kind='poi',id='go2_stunt',name='Акробатика Go2',category='gym',detail='Четыре отдельные дорожки',district_id='entertainment',status='available')
            point(0,181,kind='poi',id='robot_walk',name='H1 и робособаки',category='street',detail='Физические патрули',district_id='industry',status='available')
        for i,y in enumerate((1.8,3.4,5.)):source_rectangle('restaurant',-17.564,y-.78,-17.036,y+.78,kind='counter',name='Барная стойка')
        source_rectangle('station',-17.632,70.45,-14.368,81.55,kind='train',name='Вагон')
        source_rectangle('station',-14.3,69,-11.3,83,kind='platform')
        source_rectangle('station',-14.3,58,-11.3,69,kind='ramp')
        point(*transform_point('station',(-16,76)),kind='poi',id='station',name='Станция и погрузка',category='station',detail='Вагон и платформа',district_id='industry',status='available')
        for x,y in CAR_PARKS:features.append(rectangle(x-.998,y-2.727,x+.998,y+2.727,kind='car'))
    point(0,0,kind='start',id='start',name='Старт / главный хаб',district_id='hub',status='available')
    return dict(type='FeatureCollection',district=district,features=features,bounds=[[extent[1],extent[0]],[extent[3],extent[2]]],districts=DISTRICTS if district else {},layout_id='three-districts-v1' if district else 'small',coordinate_system='Local metres; Leaflet latlng=[y,x]')
