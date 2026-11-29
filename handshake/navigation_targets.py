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
        elif key=='start':goal=[0,0]
        else:
            # The frontmost source doorway faces the street after Rz(-90°).
            doors=[g['geometry']['coordinates'] for g in features['features'] if g['properties']['kind']=='door' and g['properties'].get('house')==p.get('house')]
            if doors:
                entry=min(doors,key=lambda q:q[0]);goal=[entry[0]-1.5,entry[1]]
        if goal is None:continue
        caption={'restaurant':'CAFE ENTRY','entrance_hall':'DOOR HALL ENTRY','workshop':'WORKSHOP ENTRY','gym':'GYM ENTRY','dance_studio':'DANCE ENTRY','station':'STATION','start':'START'}.get(key,f"HOUSE {p.get('house','')} ENTRY")
        result.append(dict(id=key,index=len(result)+1,name=p['name'],goal=goal,point=point,caption=caption))
    return result
