import numpy as np
from .send_quest_video import fit_frame


def test_portrait_has_borders_without_squashing_robot():
    frame=np.full((720,400,3),[80,120,160],np.uint8)
    frame[200:300,150:250]=[255,0,0]
    out=fit_frame(frame,1280,720)
    assert out.shape==(720,1280,3)
    np.testing.assert_array_equal(out[:,440:840],frame)
    np.testing.assert_array_equal(out[0,0],[12,16,20])
    assert np.count_nonzero(np.all(out==[255,0,0],axis=2))==10000


def test_matching_aspect_and_extreme_shapes():
    frame=np.zeros((720,1280,3),np.uint8)
    np.testing.assert_array_equal(fit_frame(frame,1280,720),frame)
    assert fit_frame(np.zeros((1,10000,3),np.uint8),1280,720).shape==(720,1280,3)
