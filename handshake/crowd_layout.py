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
