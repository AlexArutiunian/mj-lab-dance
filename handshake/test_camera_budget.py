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


def test_skeleton_suspends_only_when_unused_and_resumes_for_tracking_recording():
    from .camera_budget import unused_camera_pose
    normal=dict(timestamp=100,navigation_mode=1,carry_mode=False)
    assert unused_camera_pose(normal,101,False)
    assert unused_camera_pose(dict(normal,navigation_mode=2),101,False)
    assert not unused_camera_pose(normal,101,True)
    assert not unused_camera_pose(dict(normal,navigation_mode=0),101,False)
    assert not unused_camera_pose(dict(normal,carry_mode=True),101,False)
    assert not unused_camera_pose(normal,103,False)
    assert not unused_camera_pose({},101,False)


def test_pose_exit_restarts_camera_before_navigation_mode_switches():
    from .camera_budget import unused_camera_pose
    for state in ('STOPPING FOR POSE','STOPPED: WAITING FOR POSE'):
        assert not unused_camera_pose(dict(timestamp=100,navigation_mode=1,carry_mode=False,state=state),101,False)
