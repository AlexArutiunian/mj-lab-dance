"""Semantic navigation goals at entrances, distinct from labels/building centres."""
from .district_layout import VENUES,venue_approach,transform_point,ACROBAT_APPROACH


def targets(features):
    result=[]
    for f in features['features']:
        p=f['properties']
        if p['kind'] not in ('poi','start'):continue
        key=p['id'];point=f['geometry']['coordinates'];goal=None
        if key in VENUES:
            goal=list(venue_approach(key))
        elif key=='station':goal=list(transform_point('station',(-10.2,76)))
        elif key=='go2_stunt':goal=list(ACROBAT_APPROACH)
        elif key=='robot_walk':goal=[0,181]
        elif key=='h2_exhibit':goal=list(venue_approach('workshop'))
        elif key=='start':goal=[0,0]
        elif p.get('house') is not None:
            # The frontmost source doorway faces the street after Rz(-90°).
            doors=[g for g in features['features'] if g['properties']['kind']=='door' and g['properties'].get('house')==p.get('house') and g['properties'].get('exterior')]
            if doors:goal=min(doors,key=lambda g:g['properties']['approach'][0])['properties']['approach']
        if goal is None:continue
        caption={'warehouse':'WAREHOUSE ENTRY','restaurant':'CAFE ENTRY','entrance_hall':'DOOR HALL ENTRY','workshop':'WORKSHOP ENTRY','gym':'GYM ENTRY','dance_studio':'DANCE ENTRY','station':'STATION','start':'START','go2_stunt':'GO2 BACKFLIP','robot_walk':'H1 / GO2','h2_exhibit':'H2 EXHIBIT ENTRY'}.get(key,f"HOUSE {p.get('house','')} ENTRY")
        stable={'house0':1,'district_house0':2,'district_house2':3,'district_house1':4,'restaurant':5,'entrance_hall':6,'gym':7,'dance_studio':8,'workshop':9,'h2_exhibit':10,'go2_stunt':11,'robot_walk':12,'station':13,'start':14,'warehouse':15}
        result.append(dict(id=key,index=stable.get(key,len(result)+1),name=p['name'],goal=goal,point=point,caption=caption,district_id=p.get('district_id','hub')))
    return result
