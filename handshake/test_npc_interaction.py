from types import SimpleNamespace as S
from unittest.mock import Mock
import numpy as np
from .npc_interaction import stop_target,interaction_states


def test_ready_ack_requires_actual_stop_and_unsupported_skills_fail_closed():
    data=S(qvel=np.ones(6))
    crowd=S(chat_entities=[S(name='walker_blue',physical=True),S(name='moves_dancer_a',physical=True),S(name='bartender',physical=False)],
            walkers=[dict(resident=S(name='walker_blue'),controller=S(root_v=0))],data=data,extra=None,microduck=None,husky=None)
    stop_target(crowd,dict(npc='walker_blue'))
    assert interaction_states(crowd,now=0)['walker_blue']['state']=='stopping'
    data.qvel[:]=0
    assert interaction_states(crowd,now=1)['walker_blue']['state']=='stopping'
    assert interaction_states(crowd,now=1.5)['walker_blue']['state']=='ready'
    assert interaction_states(crowd)['moves_dancer_a']['state']=='unsupported'
    assert interaction_states(crowd)['bartender']['state']=='stopping'
    stop_target(crowd,dict(npc='bartender'))
    assert interaction_states(crowd)['bartender']['state']=='ready'
    stop_target(crowd,None)
    assert interaction_states(crowd)['walker_blue']['state']=='stopping'


def test_go2_finishes_flight_but_never_starts_another_flip_during_talk():
    from .acrobat_npcs import AcrobatCrowd
    data=S(qpos=np.array([0,0,.78,1,0,0,0,3,0,.32,1,0,0,0],float),qvel=np.zeros(12))
    c=Mock(root_q=7,root_v=6,started=0.)
    c.ready.return_value=True
    walk=Mock()
    row=dict(name='go2_stunt',mode='rest',flip=c,walk=walk,next_flip=0,home=np.array([3,0,.32,1,0,0,0]),landings=[])
    group=AcrobatCrowd.__new__(AcrobatCrowd);group.data=data;group.rows=[row];group.talk_target='go2_stunt'
    before=data.qpos.copy()
    group.prepare(1.)
    c.trigger.assert_not_called();walk.prepare.assert_called_with(1.,[0,0,0])
    row['mode']='flip';c.ready.return_value=False
    group.prepare(2.)
    c.prepare.assert_called_with(2.)
    assert row['mode']=='flip'
    np.testing.assert_array_equal(data.qpos,before)
    np.testing.assert_array_equal(data.qvel,np.zeros(12))


def test_signed_world_ack_unblocks_waiting_conversation_only_after_stop(monkeypatch):
    import time
    from . import npc_world_link as link
    from .npc_dialogue import Conversation
    monkeypatch.setattr(link,'ipc_key',lambda:b'i'*32)
    world=link.WorldLink(port=0,brain_port=0)
    brain=link.BrainLink(port=0,world_port=world.socket.getsockname()[1])
    world.brain_port=brain.socket.getsockname()[1]
    c=Conversation();c.begin('walker_blue');c.state='WAITING';brain.start(c)
    catalog=[dict(id='walker_blue',label='NPC',role='walk',physical=True,interaction=dict(state='stopping'))]
    def drive(test):
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            world.tick('walker_blue',['walker_blue'],catalog=catalog)
            if test():return
            time.sleep(.01)
        raise AssertionError('No signed interaction acknowledgement')
    try:
        drive(lambda:world.command is not None)
        assert world.command['state']=='WAITING' and c.state=='WAITING'
        catalog[0]['interaction']['state']='ready'
        drive(lambda:c.state=='LISTENING')
        assert c.speech is None
    finally:brain.close();world.close()
