"""Reduce unused camera inference only during fresh NORMAL locomotion state."""
import json
from pathlib import Path

def reduced_camera_rate(state,now,recording,requested):
    if recording or not 0<requested<=30:return 0.
    try:
        if not 0<=now-float(state['timestamp'])<2:return 0.
        if state.get('navigation_mode') in (1,2) and state.get('carry_mode') is False:return float(requested)
    except (KeyError,TypeError,ValueError):pass
    return 0.

class CameraBudget:
    def __init__(self,path=Path('/tmp/g1_physics_live.json')):
        self.path=Path(path);self.checked=-float('inf');self.state={}
    def rate(self,now,recording,requested):
        if now-self.checked>=.2:
            self.checked=now
            try:self.state=json.loads(self.path.read_text())
            except (OSError,ValueError):self.state={}
        return reduced_camera_rate(self.state,now,recording,requested)
