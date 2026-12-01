"""Read-only NPC body registry from the composed scene. Players never enter it."""
from dataclasses import dataclass

LABELS = {'walker_blue':'Консультант — NPC','walker_amber':'Сосед — NPC',
          'runner_green':'Бегун — NPC','bartender':'Бармен — NPC','trainer':'Тренер — NPC',
          'boxer_red':'Боксёр №1 — NPC','boxer_blue':'Боксёр №2 — NPC',
          'dancer_coral':'Танцор №1 — NPC','dancer_teal':'Танцор №2 — NPC',
          'moves_dancer_a':'Танцор G1 №1 — NPC','moves_dancer_b':'Танцор G1 №2 — NPC',
          'moves_karate':'Каратист G1 — NPC','moves_gym':'Спортсмен G1 — NPC',
          'microduck_walker':'Microduck-пешеход — NPC','microduck_sitstand':'Microduck-гимнаст — NPC',
          'husky_skater':'Husky-скейтбордист — NPC','h2_exhibit':'H2, статичная модель — NPC'}


@dataclass(frozen=True)
class NpcEntity:
    name: str
    label: str
    role: str
    body_ids: frozenset
    target_body: int
    physical: bool
    can_turn: bool

    def descriptor(self):
        return {'id':self.name,'label':self.label,'role':self.role,
                'physical':self.physical,'can_turn':self.can_turn}


def build_catalog(model, metadata):
    """Resolve metadata IDs to named scene bodies once, without controllers/models."""
    entities=[];seen=set()
    names={i:model.body(i).name or '' for i in range(1,model.nbody)}
    for row in metadata[:64]:
        name=row.get('name')
        if not isinstance(name,str) or name in seen or name.startswith(('player','desktop','quest')):continue
        prefixes=['npc_'+name+'_']
        if name=='husky_skater':prefixes.append('npc_husky_')
        if row.get('robot')=='omnixtreme' or name.startswith('omni'):prefixes.append('npc_omni_')
        if name=='h2_exhibit':prefixes.append('h2_exhibit_')
        ids=frozenset(i for i,body in names.items() if any(body.startswith(p) for p in prefixes))
        if not ids:continue
        target=None
        for suffix in ('head_link','head','torso_link','torso','pelvis','trunk','base_link','base'):
            target=next((i for i in sorted(ids) if any(names[i]==p+suffix for p in prefixes)),None)
            if target is not None:break
        if target is None:
            target=next((i for i in sorted(ids) if int(model.body_parentid[i]) not in ids),min(ids))
        role=str(row.get('role',row.get('robot','житель квартала')))[:100]
        if not row.get('physical',False):role+='; визуальный персонаж, физический навык не подключён'
        entities.append(NpcEntity(name,LABELS.get(name,name.replace('_',' ')+' — NPC'),role,ids,target,
                                  bool(row.get('physical',False)),name in ('walker_blue','walker_amber')))
        seen.add(name)
    return entities
