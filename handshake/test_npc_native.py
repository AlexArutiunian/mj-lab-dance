import json
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import pytest
from .launch_session import npc_voice_settings,npc_voice_command
from .quest_apk import validate_npc_voice_apk


def test_native_voice_defaults_on_in_quest_world_and_can_be_disabled():
    assert npc_voice_settings({})
    assert not npc_voice_settings({'G1_NPC_CHAT':'0'})
    assert not npc_voice_settings({'G1_WORLD':'small'})
    assert not npc_voice_settings({'G1_CROWD':'0'})


def test_native_service_start_is_local_default_and_never_implicitly_reads_key():
    with patch('urllib.request.OpenerDirector.open',side_effect=URLError('offline')):
        command=npc_voice_command({'G1_NPC_SERVER':'local'})
        assert '--world' in command and '--enable-cloud' not in command and '--key-file' not in command
        with pytest.raises(RuntimeError):
            npc_voice_command({'G1_NPC_SERVER':'local','G1_NPC_ENABLE_CLOUD':'1'})


def test_native_service_reuses_world_worker_and_rejects_standalone_worker():
    import io
    with patch('urllib.request.OpenerDirector.open',return_value=io.BytesIO(b'{"world":{"connected":false}}')):
        assert npc_voice_command({'G1_NPC_SERVER':'local'}) is None
    with patch('urllib.request.OpenerDirector.open',return_value=io.BytesIO(b'{"world":null}')):
        with pytest.raises(RuntimeError,match='stand-alone'):
            npc_voice_command({'G1_NPC_SERVER':'local'})


def test_default_start_never_spawns_speech_or_brain_on_laptop():
    with patch('urllib.request.OpenerDirector.open',side_effect=AssertionError('No laptop inference probe')):
        assert npc_voice_command({}) is None


def test_built_voice_apk_has_java_audio_native_controls_and_network_policy():
    apk=Path(__file__).resolve().parents[1]/'handshake_runs/checkpoints/20261201-npc-voice/G1Teleop.apk'
    if not apk.exists():pytest.skip('Native voice APK not built on this host')
    validate_npc_voice_apk(apk)
