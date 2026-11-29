from .camera_budget import reduced_camera_rate

def test_camera_reduction_only_for_fresh_normal_walk_and_never_recording_or_carry():
    normal=dict(timestamp=100,navigation_mode=1,carry_mode=False)
    assert reduced_camera_rate(normal,101,False,5)==5
    assert reduced_camera_rate(normal,101,True,5)==0
    assert reduced_camera_rate(dict(normal,carry_mode=True),101,False,5)==0
    assert reduced_camera_rate(dict(normal,navigation_mode=0),101,False,5)==0
    assert reduced_camera_rate(normal,103,False,5)==0
    assert reduced_camera_rate({},101,False,5)==0
    assert reduced_camera_rate(normal,101,False,0)==0
