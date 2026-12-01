from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
import pytest
from .launch_session import camera_available,check_children


def test_probe_does_not_load_pose_models_and_handles_absence_and_timeout():
    with patch('handshake.launch_session.subprocess.run',return_value=SimpleNamespace(returncode=0)) as run:
        assert camera_available('/python')
        assert 'query_devices' in run.call_args.args[0][-1]
        assert 'FAB' not in run.call_args.args[0][-1]
    with patch('handshake.launch_session.subprocess.run',return_value=SimpleNamespace(returncode=1)):
        assert not camera_available('/python')
    with patch('handshake.launch_session.subprocess.run',side_effect=subprocess.TimeoutExpired('probe',8)):
        assert not camera_available('/python')


def child(code):
    return SimpleNamespace(poll=lambda:code)


def test_optional_capture_failure_warns_once_and_preserves_world(capsys):
    children=[('capture',child(1)),('world',child(None))];warned=set()
    check_children(children,Path('/logs'),False,warned)
    assert 'продолжаю' in capsys.readouterr().out
    check_children(children,Path('/logs'),False,warned)
    assert not capsys.readouterr().out


def test_optional_npc_voice_failure_never_terminates_physics(capsys):
    warned=set()
    children=[('npc-voice',child(1)),('world',child(None))]
    check_children(children,Path('/logs'),False,warned)
    assert 'физический мир продолжает' in capsys.readouterr().out
    check_children(children,Path('/logs'),False,warned)
    assert not capsys.readouterr().out


@pytest.mark.parametrize('name,required',[('capture',True),('world',False),('fullbody',False)])
def test_required_process_failures_are_not_hidden(name,required):
    with pytest.raises(RuntimeError,match=name):
        check_children([(name,child(1))],Path('/logs'),required,set())


def test_quest_management_prefers_usb():
    from .launch_session import quest_serial
    assert quest_serial(['10.42.0.119:5555','USB123'],'10.42.0.119')=='USB123'
    assert quest_serial(['10.42.0.119:5555'],'10.42.0.119')=='10.42.0.119:5555'
    assert quest_serial([],'10.42.0.119') is None


def test_quest_start_never_waits_for_xr_first_frame():
    from .launch_session import open_quest
    with patch('handshake.launch_session.adb',return_value=SimpleNamespace(returncode=0,stdout='Starting: Intent',stderr='')) as run:
        assert open_quest('USB123')
        assert '-W' not in run.call_args.args
        assert run.call_args.args[:2]==('-s','USB123')


def test_quest_start_timeout_preserves_running_client_and_never_raises():
    from .launch_session import open_quest
    with patch('handshake.launch_session.adb',side_effect=[subprocess.TimeoutExpired('start',20),SimpleNamespace(returncode=0,stdout='1234',stderr='')]):
        assert open_quest('USB123')
    with patch('handshake.launch_session.adb',side_effect=subprocess.TimeoutExpired('adb',20)):
        assert not open_quest('USB123')
