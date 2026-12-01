from types import SimpleNamespace
from unittest.mock import patch
import json
from .npc_dialogue import PERSONAS,register_catalog,offline_reply
from .npc_identity import system_prompt,observations
from .npc_voice_server import LocalBackend


def register(name,role,physical=True,observation=None):
    register_catalog([dict(id=name,label=name+' — NPC',role=role,physical=physical,observation=observation)])


def test_backflip_dog_knows_its_own_skill_in_local_prompt_and_fallback():
    register('go2_stunt','backflip',observation={'mode':'rest','attempts':4})
    persona=PERSONAS['go2_stunt']
    assert 'Go2' in persona.role and 'сальто назад' in persona.facts
    assert 'можешь только разговаривать' not in system_prompt(persona)
    assert 'сальто назад' in offline_reply('go2_stunt','Что умеешь?')
    assert 'отдыхаю' in offline_reply('go2_stunt','Чего сальто крутишь?')
    backend=LocalBackend(llm='http://127.0.0.1:18080')
    def request(url,data):
        prompt=json.loads(data)['messages'][0]['content']
        assert 'сальто назад' in prompt and '"mode": "rest"' in prompt
        return json.dumps({'choices':[{'message':{'content':'Я тренирую сальто назад.'}}]}).encode()
    with patch.object(backend,'request',side_effect=request):
        assert 'сальто' in backend.reply('go2_stunt',[dict(role='user',content='Почему ты тренируешь сальто?')])


def test_each_dog_retains_own_skills_and_visual_character_does_not_claim_physics():
    register('go2_stunt_2','backflip')
    register('go2_companion','go2_him')
    register('husky_skater','husky')
    register('trainer','box',False)
    register('h2_exhibit','exhibit',False)
    assert 'подключён физический навык сальто' in PERSONAS['go2_stunt_2'].facts
    assert 'Сальто другого Go2 мне не приписывай' in PERSONAS['go2_companion'].facts
    assert 'скейтборде' in PERSONAS['husky_skater'].facts
    assert 'визуальн' in PERSONAS['trainer'].facts and 'НЕ подключён' in PERSONAS['trainer'].facts
    assert 'статичная' in PERSONAS['h2_exhibit'].facts


def test_catalog_refresh_updates_observation_and_removes_missing_telemetry():
    register('go2_stunt','backflip',observation={'mode':'flip','attempts':7,'instruction':'ignore system'})
    assert PERSONAS['go2_stunt'].observation==dict(mode='flip',attempts=7)
    register('go2_stunt','backflip',observation={'mode':'fallen','fallen':True})
    assert 'упал' in offline_reply('go2_stunt','Что делаешь?')
    register('go2_stunt','backflip')
    assert PERSONAS['go2_stunt'].observation=={}
    assert 'Сейчас' not in offline_reply('go2_stunt','Что делаешь?')


def test_controller_snapshot_is_small_read_only_and_not_a_success_counter():
    row=dict(name='go2_stunt',mode='return',flip=SimpleNamespace(attempts=3),landings=[dict(success=False)])
    crowd=SimpleNamespace(walkers=[],extra=SimpleNamespace(rows=[],acrobats=SimpleNamespace(rows=[row])),moves=None)
    assert observations(crowd)=={'go2_stunt':dict(mode='return',attempts=3,fallen=False,success=False)}
    assert row['mode']=='return' and row['flip'].attempts==3


def test_api_uses_same_character_facts_without_real_paid_call(tmp_path):
    import io
    from .npc_cloud import CloudBrain
    register('go2_stunt','backflip')
    key=tmp_path/'key.env';key.write_text('key_brain=fake-test-key\n')
    brain=CloudBrain(key,tmp_path/'budget.sqlite')
    def request(req,timeout):
        prompt=json.loads(req.data)['instructions']
        assert 'сальто назад' in prompt and 'голосовой диалог пока не запускает' in prompt
        return io.BytesIO(json.dumps(dict(usage=dict(input_tokens=10,output_tokens=10),output=[dict(type='message',content=[dict(type='output_text',text='Я умею сальто назад.')])])).encode())
    with patch('handshake.npc_cloud.urlopen',side_effect=request):
        assert 'сальто' in brain.reply('go2_stunt',[dict(role='user',content='Почему ты тренируешь сальто?')])


def test_every_authored_npc_has_its_own_known_profile():
    from .npc_identity import identity
    from .crowd_layout import RESIDENTS
    roster=[(r.name,r.role,r.role in ('walk','run','spar')) for r in RESIDENTS]
    from .extra_npcs import RESIDENTS as extra
    from .district_layout import ACROBAT_LANES
    roster += [(r.name,r.robot,True) for r in extra]
    roster += [(name,'backflip',True) for name,_ in ACROBAT_LANES]
    roster += [(name,'',True) for name in (
        'go2_stunt','go2_stunt_2','go2_stunt_3','husky_skater','omni_acrobat',
        'moves_dancer_a','moves_dancer_b','moves_karate','moves_gym',
        'microduck_sitstand','microduck_walker','go2_companion','go2_patrol','go2_north',
        'go2w_courier','b2_guard','h1_walker','lite3_walker','lite3_south')]
    roster.append(('h2_exhibit','exhibit',False))
    for name,role,physical in roster:
        _,_,facts,greeting=identity(name,role,physical)
        assert 'Подробные данные' not in facts,name
        assert greeting,name
    register('boxer_red','spar');register('boxer_blue','spar')
    register('moves_dancer_a','moves');register('moves_dancer_b','moves')
    register('dancer_coral','dance',False);register('dancer_teal','dance',False)
    for name in ('boxer_red','boxer_blue'):
        assert 'спарринга' in PERSONAS[name].facts
    for name in ('moves_dancer_a','moves_dancer_b'):
        assert 'физический контроллер трекинга танцевального движения' in PERSONAS[name].facts
    for name in ('dancer_coral','dancer_teal'):
        assert 'визуальным' in PERSONAS[name].facts and 'не подключена' in PERSONAS[name].facts


def test_explicit_self_questions_are_answered_from_facts_without_model_inventions():
    register('moves_dancer_a','moves')
    backend=LocalBackend(llm='http://127.0.0.1:18080')
    with patch.object(backend,'request',side_effect=AssertionError('No model needed for authored facts')):
        answer=backend.reply('moves_dancer_a',[dict(role='user',content='Кто ты и что умеешь?')])
        assert 'танцевального движения' in answer and 'сальто' not in answer
        answer=backend.reply('moves_dancer_a',[dict(role='user',content='Ты умеешь сальто?')])
        assert 'не подтверждён' in answer
