"""Small local arm reference library, not a learned speech gesture generator.

Only named arm reference joints change; SONIC retains root, legs and motor control.
Amplitude is smoothly ramped on state changes. No qpos/forces are written here.
"""
import array
import io
import math
import sys
import wave


def speech_features(wav):
    with wave.open(io.BytesIO(wav), 'rb') as source:
        rate, channels, width, count = source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes()
        if width != 2 or not 1 <= channels <= 2 or not 8000 <= rate <= 96000 or count/rate > 30:
            return None
        samples = array.array('h', source.readframes(count))
    if sys.byteorder != 'little':
        samples.byteswap()
    block = max(1, round(rate*.1))*channels
    energy = [math.sqrt(sum((sample/32768)**2 for sample in samples[i:i+block])/len(samples[i:i+block]))
              for i in range(0, len(samples), block)]
    peak = max(energy, default=0)
    return {'duration': count/rate, 'envelope': [round(min(1., e/max(peak, .001)), 2) for e in energy], 'dt': .1}


class LocalGestureReference:
    def __init__(self, base, joint_names, limits):
        self.base = base
        self.joints = []
        for name, gain in [('left_shoulder_pitch_joint', -.055), ('right_shoulder_pitch_joint', -.055),
                           ('left_elbow_joint', .085), ('right_elbow_joint', .065)]:
            if name in joint_names:
                index = joint_names.index(name)
                self.joints.append((index, gain, limits[index]))
        if len(self.joints) != 4:
            raise ValueError('Local gesture requires four named G1 arm joints')
        self.initial = self.target = 0.
        self.start = 0.
        self.duration = .6

    def level(self, t):
        u = max(0., min(1., (t-self.start)/self.duration))
        value = self.initial+(self.target-self.initial)*u*u*(3-2*u)
        rate = (self.target-self.initial)*6*u*(1-u)/self.duration
        return value, rate

    def set_state(self, speaking, t):
        target = float(bool(speaking))
        if target != self.target:
            self.initial = self.level(t)[0]
            self.target, self.start = target, t

    def at(self, t):
        q, v = self.base.at(t)
        q, v = q.copy(), v.copy()
        level, rate = self.level(t)
        # A subdued alternating speech beat. This is a local reference fallback,
        # not semantic generation or an assertion of ProAct/ECHO-G integration.
        for number, (index, gain, limits) in enumerate(self.joints):
            phase = 2*math.pi*.7*t+number*.6
            wave_value = .5+.5*math.sin(phase)
            delta = gain*level*wave_value
            derivative = gain*(rate*wave_value+level*.5*2*math.pi*.7*math.cos(phase))
            value = q[7+index]+delta
            if limits[0] <= value <= limits[1]:
                q[7+index] = value
                v[index] += derivative
        return q, v

    def at_many(self, times):
        import numpy as np
        times = np.asarray(times, float)
        if hasattr(self.base, 'at_many'):
            q, v = self.base.at_many(times)
            q, v = q.copy(), v.copy()
        else:
            frames = [self.base.at(float(t)) for t in times]
            q = np.array([a for a, _ in frames]).reshape(len(times), -1) if len(times) else np.empty((0,36))
            v = np.array([b for _, b in frames]).reshape(len(times), -1) if len(times) else np.empty((0,29))
        u = np.clip((times-self.start)/self.duration, 0., 1.)
        level = self.initial+(self.target-self.initial)*u*u*(3-2*u)
        rate = (self.target-self.initial)*6*u*(1-u)/self.duration
        for number, (index, gain, limits) in enumerate(self.joints):
            phase = 2*np.pi*.7*times+number*.6
            wave_value = .5+.5*np.sin(phase)
            value = q[:,7+index]+gain*level*wave_value
            derivative = gain*(rate*wave_value+level*.5*2*np.pi*.7*np.cos(phase))
            valid = (limits[0] <= value) & (value <= limits[1])
            q[valid,7+index] = value[valid]
            v[valid,index] += derivative[valid]
        return q, v
