"""The synthetic-player benchmark must instantiate Lobby, not a tracker."""
import runpy,sys
from unittest.mock import patch
from .check_world_stages import worker,stages
from .desktop_lan import Lobby
from .crowd_boxing import Boxing
from .sonic_tracker import SonicTracker
from . import crowd_layout


def test_connected_player_fixture_and_role_filter_without_gpu():
    seen=[]
    def run_world(*args,**kwargs):
        lobby=Lobby(2)
        seen.extend([lobby.command(i)['occupied'] for i in range(2)])
        import time
        time.sleep(1.05)
        assert len(lobby.views())==2
        assert all(lobby.command(i)['active'] for i in range(2))
        lobby.close()
        assert all(r.role in ('walk','run','box','idle','spar') for r in crowd_layout.selected_residents())
    original_argv=sys.argv
    try:
        sys.argv=['test','--']
        with patch.object(Lobby,'__init__',Lobby.__init__),patch.object(SonicTracker,'__init__',SonicTracker.__init__),patch.object(Boxing,'prepare',Boxing.prepare),patch.object(crowd_layout,'selected_residents',crowd_layout.selected_residents),patch.object(runpy,'run_module',side_effect=run_world):
            worker(stages()[-1])
    finally:sys.argv=original_argv
    assert seen==[True,True]
