"""Camera-free arm transport and isolation from the locomotion reference."""
from types import SimpleNamespace
import numpy as np
from .quest_tracking import PACKET
from .quest_tracking_hub import valid_packet
from .quest_upper_live import targets,UPPER
from .replay_sorter_ik import XR_TO_ROBOT
from .sonic_navigation import NavigationUpperBody


def sample():
    row=np.zeros(177);row[:3]=[0,1.7,0];row[6]=1
    for eo,wo,sign,ho in [(7,13,1,27),(10,20,-1,102)]:
        # Forward arms in OpenXR (-Z), symmetric shoulders.
        row[eo:eo+3]=[-sign*.18,1.45,-.25]
        row[wo:wo+3]=[-sign*.18,1.45,-.5]
        row[wo+6]=1
        hand=row[ho:ho+75].reshape(25,3);hand[:]=row[wo:wo+3]
        hand[11,2]-=.1;hand[6,1]+=.04;hand[21,1]-=.04
    return row


def test_packet_rejects_bad_schema_and_nonfinite():
    row=sample();raw=PACKET.pack(b'G1BT',1,1,5,*row)
    assert valid_packet(raw)==5
    assert valid_packet(raw[:-1]) is None
    assert valid_packet(PACKET.pack(b'G1BT',2,1,5,*row)) is None
    row[20]=np.nan
    assert valid_packet(PACKET.pack(b'G1BT',1,1,5,*row)) is None
    assert UPPER.size==164


def test_targets_preserve_forward_direction_and_ignore_head_rotation():
    names=[s+n for s in ('left','right') for n in ('_shoulder_pitch_link','_elbow_link','_wrist_yaw_link')]
    model=SimpleNamespace(getFrameId=lambda name:names.index(name))
    neutral=SimpleNamespace(oMf=[SimpleNamespace(translation=np.array(p)) for p in
        [[0,.18,.4],[0,.18,.15],[0,.18,-.1],[0,-.18,.4],[0,-.18,.15],[0,-.18,-.1]]])
    row=sample();base=targets(row,np.eye(3),model,neutral)
    assert base[0][0][0,3]>.4 and base[1][0][0,3]>.4
    assert base[0][0][1,3]>0 and base[1][0][1,3]<0
    row[3:7]=[0,.70710678,0,.70710678]
    changed=targets(row,np.eye(3),model,neutral)
    np.testing.assert_allclose(base,changed)


def test_camera_free_arms_preserve_planned_waist_and_legs():
    q=np.arange(36,dtype=float)*.01;v=np.arange(29,dtype=float)*.01
    planner=SimpleNamespace(at=lambda t:(q.copy(),v.copy()))
    wrapper=NavigationUpperBody(planner,q)
    assert wrapper.update_arms(np.ones(14),.02)
    actual,velocity=wrapper.at(1)
    np.testing.assert_array_equal(actual[:22],q[:22])
    np.testing.assert_array_equal(velocity[:15],v[:15])
    assert np.max(abs(actual[22:]-q[22:]))<=.03000001
    previous=wrapper.upper.copy()
    assert not wrapper.update_arms(np.full(14,np.nan),.02)
    np.testing.assert_array_equal(wrapper.upper,previous)
