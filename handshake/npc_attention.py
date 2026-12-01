"""Privileged simulation visibility and locomotion targets for existing G1 walkers."""
import math
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def visible(model, data, start, target, hero_root, npc_root):
    vector = target-start
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return False
    direction = vector/length
    travel = 0.
    hit = np.array([-1], np.int32)
    # Solid environment, visual surfaces and robots, excluding decorative signs.
    groups = np.array([1, 1, 0, 1, 1, 1], np.uint8)
    for _ in range(24):
        distance = mujoco.mj_ray(model, data, start+direction*travel, direction, groups, 1, -1, hit)
        if distance < 0 or travel+distance >= length:
            return True
        body = int(model.geom_bodyid[int(hit[0])])
        root = int(model.body_rootid[body])
        if (body in npc_root if isinstance(npc_root, frozenset) else root == npc_root):
            return True
        if root != hero_root:
            return False
        travel += distance+1e-5
    return False


def candidates(hero, walkers, root_name='pelvis'):
    """Fresh Quest head yaw/pitch if supplied; torso heading is an explicit fallback."""
    m, d = hero.model, hero.data
    hero_root = m.body(root_name).id
    rq=getattr(hero,'root_q',0)
    origin = d.qpos[rq:rq+3].copy()
    origin[2] += .55
    forward = Rotation.from_quat(d.qpos[rq+np.array([4, 5, 6, 3])]).apply([1., 0, 0])
    heading, pitch = getattr(hero, 'viewer_heading', None), getattr(hero, 'viewer_pitch', None)
    if heading is not None and pitch is not None and np.isfinite([heading, pitch]).all():
        forward = np.array([math.cos(pitch)*math.cos(heading), math.cos(pitch)*math.sin(heading), math.sin(pitch)])
    else:
        forward[2] = 0
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return None, []
    forward /= norm
    found = []
    eligible = []
    for row in walkers:
        if hasattr(row,'target_body'):
            # Authored visual residents can speak but are never given physical
            # turn/gesture commands. Body IDs also cover flattened mocap rigs.
            target=d.xpos[row.target_body].copy()
            delta=target-origin;distance=float(np.linalg.norm(delta))
            if not .25 < distance <= 3.:continue
            if not visible(m,d,origin,target,hero_root,row.body_ids):continue
            eligible.append(row.name)
            score=float(np.dot(forward,delta)/max(distance,1e-6))
            if score >= math.cos(math.radians(18)):found.append((score,-distance,row.name))
            continue
        name = row['resident'].name
        # Do not interrupt runners, boxing, dancing or mocap-only venue actors.
        if name not in ('walker_blue', 'walker_amber') or row.get('fallen'):
            continue
        c = row['controller']
        target = d.qpos[c.root_q:c.root_q+3].copy()
        target[2] += .55
        delta = target-origin
        distance = np.linalg.norm(delta)
        if not .25 < distance <= 3.:
            continue
        root = m.body('npc_'+name+'_pelvis').id
        if not visible(m, d, origin, target, hero_root, root):
            continue
        eligible.append(name)
        score = float(np.dot(forward, delta)/max(distance, 1e-6))
        if score >= math.cos(math.radians(18)):
            found.append((score, -distance, name))
    return (max(found)[2] if found else None), eligible


def turn_command(npc_position, hero_position, actual_yaw):
    delta = np.asarray(hero_position[:2])-np.asarray(npc_position[:2])
    angle = math.atan2(delta[1], delta[0])
    error = math.atan2(math.sin(angle-actual_yaw), math.cos(angle-actual_yaw))
    return [0., 0., float(np.clip(1.3*error, -.45, .45))]
