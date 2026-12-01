"""Export the scene's actual floor polygons/placements as local metric GeoJSON."""
from pathlib import Path
import json
import os
from .district_layout import EXTRA_HOUSES,VENUES,FREIGHT,CAR_PARKS,original_house_offset


def feature(geometry_type,coordinates,**properties):
    return dict(type='Feature',geometry=dict(type=geometry_type,coordinates=coordinates),properties=properties)


def rectangle(x0,y0,x1,y1,**properties):
    return feature('Polygon',[[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]],**properties)


def build_features(scene_root=Path.home()/'.cache/g1-world/assets/scenes/procthor-10k-train',district=True):
    scene_root=Path(scene_root);features=[]
    def point(x,y,**kw):features.append(feature('Point',[x,y],**kw))
    extent=(-24,-22,27,140) if district else (-8,-16,25,36)
    features.append(rectangle(*extent,kind='land'))
    features.append(rectangle(-2,-16,2,132 if district else 33,kind='road',name='Улица'))
    for x0,x1 in [(-5.7,-2.3),(2.1,4.7)]:features.append(rectangle(x0,-16,x1,132 if district else 33,kind='sidewalk'))
    placements=[(3,original_house_offset(scene_root/'train_3_ceiling.xml'),'house0')]
    placements+= [(i,y,f'district_house{i}') for i,y in EXTRA_HOUSES] if district else [(3,original_house_offset(scene_root/'train_3_ceiling.xml')+18,'house1')]
    room_titles={'Kitchen':'Кухня','Bedroom':'Спальня','LivingRoom':'Гостиная','Bathroom':'Ванная'}
    for number,(index,y,prefix) in enumerate(placements,1):
        source=json.loads((scene_root/f'train_{index}.json').read_text())
        all_points=[]
        for room in source['rooms']:
            polygon=[[5+p['z'],y-p['x']] for p in room['floorPolygon']];all_points+=polygon
            features.append(feature('Polygon',[polygon+[polygon[0]]],kind='room',house=number,name=room_titles.get(room.get('roomType'),room.get('roomType','Комната'))))
        center=[sum(p[k] for p in all_points)/len(all_points) for k in [0,1]]
        count=len(source['rooms']);point(*center,kind='poi',id=prefix,name=f'Дом {number}',house=number,detail=f'{count} комн.',category='home')
        # Exterior door position is the source body pose transformed by the exact placement.
        import xml.etree.ElementTree as ET
        meta=json.loads((scene_root/f'train_{index}_metadata.json').read_text())
        xml=ET.parse(scene_root/f'train_{index}_ceiling.xml').getroot()
        for name,info in meta['objects'].items():
            if info.get('category')!='Doorway':continue
            body=xml.find(f'worldbody/body[@name="{name}"]')
            if body is None:continue
            pos=list(map(float,body.get('pos','0 0 0').split()))
            point(5+pos[1],y-pos[0],kind='door',name='Дверь',house=number)
    if district:
        for key,zone in VENUES.items():
            x,y=zone['center'];hx,hy=zone['half']
            features.append(rectangle(x-hx,y-hy,x+hx,y+hy,kind='venue',id=key,name=zone['title']))
            point(x,y,kind='poi',id=key,name=zone['title'],category=key,detail={'warehouse':'Конвейер, посылки, место G1 / LeRobot', 'restaurant':'Бутылка и стакан','entrance_hall':'Двери и турникет','workshop':('Верстаки, пульт и экспонат H2' if os.environ.get('G1_EXTRA_NPCS','1')=='1' else 'Верстаки и пульт'),'gym':'Ринг и тренировки','dance_studio':'Танцующие G1'}[key])
            for cy,width in zone['openings']:
                point(x+hx,cy,kind='door',name='Вход',width=width)
                features.append(rectangle(-8,cy-1,-4,cy+1,kind='path'))
        for i,y in enumerate([1.8,3.4,5.]):features.append(rectangle(-17.564,y-.78,-17.036,y+.78,kind='counter',name='Барная стойка'))
        if os.environ.get('G1_EXTRA_NPCS','1')=='1':
            point(-13,51,kind='poi',id='h2_exhibit',name='Экспонат H2',category='workshop',detail='Модель H2, без политики')
            point(-5,-12,kind='poi',id='go2_stunt',name='Акробатика Go2',category='gym',detail='4 дорожки: сальто, возврат пешком, повтор')
            point(0,71,kind='poi',id='robot_walk',name='H1 и робособаки',category='street',detail=('H1, B2, Go2W, Go2 и Lite3, физические политики' if os.environ.get('G1_NPC_POPULATION','full')=='full' else 'H1, Go2 и Lite3, физические политики'))
        point(-17.3,3.4,kind='bar',name='Барная стойка')
        x,y=FREIGHT;features.append(rectangle(x-1.632,y-5.55,x+1.632,y+5.55,kind='train',name='Грузовой вагон'))
        features.append(rectangle(-14.3,69,-11.3,83,kind='platform'))
        features.append(rectangle(-14.3,58,-11.3,69,kind='ramp'))
        point(-16,76,kind='poi',id='station',name='Станция',detail='Вагон и платформа',category='station')
        for x,y in CAR_PARKS:features.append(rectangle(x-.998,y-2.727,x+.998,y+2.727,kind='car'))
    point(0,0,kind='start',id='start',name='Старт')
    return dict(type='FeatureCollection',district=district,features=features,bounds=[[extent[1],extent[0]],[extent[3],extent[2]]],coordinate_system='Local metres: x right, y up; Leaflet latlng=[y,x]')
