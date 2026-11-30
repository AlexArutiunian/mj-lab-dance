"""Bounded CPU FK cache for non-contact visual performers only."""
from collections import OrderedDict
import math
import mujoco
import numpy as np


class VisualKinematics:
    def __init__(self, model, joint_qpos, pose, period=None, rate=50, capacity=6000):
        if rate <= 0 or capacity < 1 or (period is not None and period <= 0):
            raise ValueError('Invalid visual cache configuration')
        self.model = model
        self.data = mujoco.MjData(model)
        self.joint_qpos = np.asarray(joint_qpos)
        self.pose = pose
        self.period = period
        self.ticks = math.ceil(period * rate) if period is not None else 1
        self.capacity = capacity
        self.cache = OrderedDict()
        self.hits = self.misses = 0

    def at(self, timestamp):
        if not np.isfinite(timestamp):
            raise ValueError('Nonfinite visual time')
        key = round((timestamp % self.period) * self.ticks / self.period) % self.ticks if self.period else 0
        if key in self.cache:
            self.hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.misses += 1
        q = self.pose(key * self.period / self.ticks if self.period else 0.)
        self.data.qpos[:7] = q[:7]
        self.data.qpos[self.joint_qpos] = q[7:]
        mujoco.mj_kinematics(self.model, self.data)
        result = self.data.xpos.copy(), self.data.xquat.copy()
        for array in result:
            array.setflags(write=False)
        self.cache[key] = result
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result
