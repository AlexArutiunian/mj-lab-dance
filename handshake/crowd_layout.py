"""Metre placements and roles, shared by map, scene and crowd controllers."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Resident:
    name: str
    role: str
    xy: tuple
    yaw: float = 0.
    phase: float = 0.
    color: tuple = (.25,.65,.85,1.)

RESIDENTS=(
    Resident('walker_blue','walk',(-.9,10.),1.570796, color=(.18,.58,.9,1)),
    Resident('walker_amber','walk',(.9,24.),-1.570796,color=(.95,.56,.16,1)),
    Resident('runner_green','run',(0.,45.),1.570796,color=(.3,.78,.42,1)),
    Resident('boxer_red','spar',(-15.,-12.475),1.570796,0,(.9,.22,.18,1)),
    Resident('boxer_blue','spar',(-15.,-11.525),-1.570796,2.4,(.16,.45,.92,1)),
    Resident('trainer','box',(-10.5,-15.),1.570796,8.,(.7,.4,.9,1)),
    Resident('dancer_coral','dance',(-14.,92.5),0.,0,(.95,.42,.5,1)),
    Resident('dancer_teal','dance',(-14.,96.),0.,5.,(.15,.8,.74,1)),
    Resident('bartender','idle',(-18.4,3.4),0.,0,(.92,.92,.94,1)),
)
ROUTES={
    'walker_blue':((-.9,10.),(-.9,20.)),
    'walker_amber':((.9,24.),(.9,14.)),
    'runner_green':((0.,45.),(0.,57.)),
}


# Venue actors move with their authored building frame; patrols use the shared
# street routes rather than legacy coordinates.
from dataclasses import replace
from math import atan2
from .district_layout import transform_point,PLACEMENTS,NPC_ROUTES
_updated=[]
for _r in RESIDENTS:
    if _r.role in ('walk','run'):
        _route=NPC_ROUTES[_r.name];_d=(_route[1][0]-_route[0][0],_route[1][1]-_route[0][1])
        _updated.append(replace(_r,xy=_route[0],yaw=atan2(_d[1],_d[0])))
    else:
        _key='restaurant' if _r.role=='idle' else 'dance_studio' if _r.role=='dance' else 'gym'
        _updated.append(replace(_r,xy=transform_point(_key,_r.xy),yaw=_r.yaw+PLACEMENTS[_key][1]))
RESIDENTS=tuple(_updated)
ROUTES={r.name:NPC_ROUTES[r.name] for r in RESIDENTS if r.role in ('walk','run')}


def selected_residents():
    """The experimental physical dance profile replaces only visual dancers."""
    import os
    return tuple(r for r in RESIDENTS if r.role!='dance') if os.environ.get('G1_MOVES_NPCS','0')=='1' else RESIDENTS
