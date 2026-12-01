"""Semantic navigation goals at entrances, distinct from labels/building centres."""
from .district_layout import VENUES


def targets(features):
    result=[]
    for f in features['features']:
        p=f['properties']
        if p['kind'] not in ('poi','start'):continue
        key=p['id'];point=f['geometry']['coordinates'];goal=None
        if key in VENUES:
            zone=VENUES[key];goal=[zone['center'][0]+zone['half'][0]+1.5,zone['center'][1]]
        elif key=='station':goal=[-10.2,76]
        elif key=='go2_stunt':goal=[-1,-12]
        elif key=='robot_walk':goal=[0,71]
        elif key=='h2_exhibit':goal=[-6.5,48]
        elif key=='start':goal=[0,0]
        elif p.get('house') is not None:
            # The frontmost source doorway faces the street after Rz(-90°).
            doors=[g['geometry']['coordinates'] for g in features['features'] if g['properties']['kind']=='door' and g['properties'].get('house')==p.get('house')]
            if doors:
                entry=min(doors,key=lambda q:q[0]);goal=[entry[0]-1.5,entry[1]]
        if goal is None:continue
        caption={'warehouse':'WAREHOUSE ENTRY','restaurant':'CAFE ENTRY','entrance_hall':'DOOR HALL ENTRY','workshop':'WORKSHOP ENTRY','gym':'GYM ENTRY','dance_studio':'DANCE ENTRY','station':'STATION','start':'START','go2_stunt':'GO2 BACKFLIP','robot_walk':'H1 / GO2','h2_exhibit':'H2 EXHIBIT ENTRY'}.get(key,f"HOUSE {p.get('house','')} ENTRY")
        result.append(dict(id=key,index=len(result)+1,name=p['name'],goal=goal,point=point,caption=caption))
    return result
