from types import SimpleNamespace
import json
import time

import mujoco
import numpy as np
import pytest
from .npc_attention import candidates
from .npc_catalog import build_catalog
from .npc_dialogue import Conversation, PERSONAS, register_catalog
from . import npc_world_link as link


def scene(wall=False):
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody>'+
        ('<geom type="box" pos="1 0 1" size=".05 2 2" group="1"/>' if wall else '')+
        '<body name="pelvis" pos="0 0 .78"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>'
        '<body name="npc_bartender_torso_link" mocap="true" pos="2 0 1.1"><geom type="sphere" size=".18" group="1"/></body>'
        '<body name="npc_bartender_head_link" mocap="true" pos="2 0 1.4"><geom type="sphere" size=".12" group="1"/></body>'
        '<body name="npc_boxer_red_pelvis" pos="0 2 .78"><freejoint/><geom type="sphere" size=".15" mass="1"/></body>'
        '<body name="player_1_pelvis" pos="1 1 .78"><freejoint/><geom type="sphere" size=".15" mass="1"/></body>'
        '</worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    rows=[dict(name='bartender',role='idle',physical=False),dict(name='boxer_red',role='spar',physical=True),
          dict(name='player_1',role='human',physical=True)]
    hero=SimpleNamespace(model=model,data=data,viewer_heading=0.,viewer_pitch=0.)
    return hero,build_catalog(model,rows)


def test_catalog_includes_visual_and_sport_npcs_but_never_players():
    hero,entities=scene()
    assert {e.name for e in entities}=={'bartender','boxer_red'}
    assert all(not e.can_turn for e in entities)
    before=[hero.data.qpos.copy(),hero.data.qvel.copy(),hero.data.ctrl.copy()]
    focused,near=candidates(hero,entities)
    assert focused=='bartender' and 'boxer_red' in near
    hero.viewer_heading=np.pi/2
    assert candidates(hero,entities)[0]=='boxer_red'
    for current,original in zip([hero.data.qpos,hero.data.qvel,hero.data.ctrl],before):
        np.testing.assert_array_equal(current,original)


def test_catalog_focus_cannot_select_npc_through_wall():
    hero,entities=scene(wall=True)
    focused,near=candidates(hero,entities)
    assert focused is None and 'bartender' not in near


def test_live_registry_from_authenticated_world_registers_additional_persona(monkeypatch):
    monkeypatch.setattr(link,'ipc_key',lambda:b'c'*32)
    world=link.WorldLink(port=0,brain_port=0)
    brain=link.BrainLink(port=0,world_port=world.socket.getsockname()[1])
    world.brain_port=brain.socket.getsockname()[1];world.focus.dwell=0
    conversation=Conversation();brain.start(conversation)
    npc='catalog_test_robot'
    catalog=[dict(id=npc,label='Робот из сцены — NPC',role='спортсмен',physical=True,can_turn=False)]
    try:
        until=time.monotonic()+2
        while npc not in brain.snapshot().get('npc_ids',[]) and time.monotonic()<until:
            world.tick(npc,[npc],catalog=catalog);time.sleep(.01)
        assert brain.can_talk(npc)
        assert npc in PERSONAS
        assert conversation.begin(npc)
    finally:
        brain.close();world.close()
        PERSONAS.pop(npc,None)


def test_player_named_catalog_entry_cannot_be_registered():
    register_catalog([dict(id='player_1',label='Человек',role='human')])
    assert 'player_1' not in PERSONAS


def test_crowd_reads_residents_from_composed_district():
    # compose_world nests resident metadata under district, not at the top level.
    import ast
    from pathlib import Path
    tree=ast.parse(Path(__file__).with_name('crowd.py').read_text())
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='build_catalog')
    hero,expected=scene()
    hero.world_info={'district':{'residents':[dict(name='bartender',role='idle',physical=False)]}}
    owner=SimpleNamespace(hero=hero,model=hero.model)
    actual=eval(compile(ast.Expression(call),'crowd catalog','eval'),{'build_catalog':build_catalog,'self':owner})
    assert [row.name for row in actual]==['bartender']
