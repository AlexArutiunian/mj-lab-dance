"""Read-only acknowledgement of actuator-driven stops, never a physics pause."""
import numpy as np
import time


def stop_target(crowd,command):
    npc=command.get('npc') if command else None
    for name in ('extra','microduck','husky'):
        group=getattr(crowd,name,None)
        if group is not None:group.talk_target=npc
    crowd.talk_target=npc
    return npc


def interaction_states(crowd,now=None):
    """Only controllers with a supported stop command may acknowledge ready."""
    target=getattr(crowd,'talk_target',None)
    now=time.monotonic() if now is None else now
    stable=getattr(crowd,'talk_stable_since',{})
    crowd.talk_stable_since=stable
    result={}
    for entity in crowd.chat_entities:
        name=entity.name
        if not entity.physical:
            result[name]={'state':'ready' if name==target else 'stopping','reason':'Визуальный персонаж приостанавливает показ движения.'}
        else:
            result[name]={'state':'unsupported','reason':'Для этого навыка пока нет проверенного перехода в спокойный режим разговора.'}
    def stationary(name,root_v,data,extra=True):
        if name!=target or not extra:
            stable.pop(name,None)
            result[name]={'state':'stopping','reason':'NPC завершает движение перед разговором.'}
        else:
            speed=float(np.linalg.norm(data.qvel[root_v:root_v+6]))
            if not np.isfinite(speed) or speed>=.2:stable.pop(name,None)
            else:stable.setdefault(name,now)
            ready=name in stable and now-stable[name]>=.4
            result[name]={'state':'ready' if ready else 'stopping',
                          'reason':'NPC останавливается; микрофон включится после остановки.'}
    for row in crowd.walkers:
        stationary(row['resident'].name,row['controller'].root_v,crowd.data)
    extra=getattr(crowd,'extra',None)
    if extra is not None:
        for row in extra.rows:stationary(row['resident'].name,row['controller'].root_v,crowd.data)
        for row in extra.acrobats.rows:
            stationary(row['name'],row['walk'].root_v,crowd.data,row['mode'] not in ('flip','fallen'))
    micro=getattr(crowd,'microduck',None)
    if micro is not None:
        for c in micro.rows:
            # Microduck free joint address resolved from the actual controller mapping.
            root=c.root_v
            stationary(c.name,root,c.data,not c.failed)
    # Husky's speed command is a reference, not a brake for its passive wheels.
    # It cannot acknowledge a complete stop until the board itself settles.
    husky=getattr(crowd,'husky',None)
    if husky is not None:
        # Stop transition on a moving board still needs qualification; fail closed.
        result['husky_skater']={'state':'unsupported','reason':'Остановка скейтборда для разговора ещё не проверена.'}
    return result
