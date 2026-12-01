import io
import math
import wave
import numpy as np
import pytest
from .npc_gestures import LocalGestureReference, speech_features


def test_named_arm_only_reference_and_consistent_future_velocity():
    class Base:
        def at(self, t):
            q = np.r_[0,0,.78,1,0,0,0,np.zeros(29)]
            return q, np.zeros(29)
    names = [f'joint{i}' for i in range(29)]
    indices = [28, 17, 26, 15]
    for i, name in zip(indices, ['left_shoulder_pitch_joint','right_shoulder_pitch_joint','left_elbow_joint','right_elbow_joint']):
        names[i] = name
    reference = LocalGestureReference(Base(), names, [(-2,2)]*29)
    reference.set_state(True, 0.)
    q, v = reference.at(.4)
    base, _ = Base().at(.4)
    unchanged = [i for i in range(36) if i not in [7+j for j in indices]]
    np.testing.assert_array_equal(q[unchanged], base[unchanged])
    epsilon = 1e-6
    numerical = (reference.at(.4+epsilon)[0][7:]-reference.at(.4-epsilon)[0][7:])/(2*epsilon)
    np.testing.assert_allclose(v, numerical, atol=1e-8)
    future, velocity = reference.at_many([.4,.42,.58])
    assert future.shape == (3,36) and velocity.shape == (3,29)
    assert not np.array_equal(future[0], future[-1])
    reference.set_state(False, .5)
    np.testing.assert_allclose(reference.at(1.11)[0], Base().at(1.11)[0])


def test_pcm_envelope_duration_without_persistent_recording():
    target = io.BytesIO()
    with wave.open(target, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes((np.sin(np.arange(16000)*2*math.pi*220/16000)*10000).astype('<i2').tobytes())
    result = speech_features(target.getvalue())
    assert result['duration'] == 1.
    assert len(result['envelope']) == 10
    assert all(0 <= x <= 1 for x in result['envelope'])
