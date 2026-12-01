"""Reject dashboard APKs without the bundled font required by TinyUI."""
import json
from zipfile import ZipFile,BadZipFile

def validate_dashboard_apk(path):
    try:
        with ZipFile(path) as archive:
            font=json.loads(archive.read('res/raw/efigs.fnt'))
            atlas=archive.read('res/raw/efigs_sdf.ktx')
        if len(font.get('Glyphs',[]))<64:raise ValueError('font has no usable glyph table')
        if not atlas.startswith(b'\xabKTX 11\xbb\r\n\x1a\n'):raise ValueError('invalid font atlas')
    except (OSError,KeyError,ValueError,BadZipFile) as error:
        raise ValueError(f'APK dashboard font is missing or invalid: {path}. Rebuild with prepareG1FontResources.') from error


def validate_npc_voice_apk(path):
    """Reject stale APKs: both Java audio transport and native UI hooks must exist."""
    validate_dashboard_apk(path)
    try:
        with ZipFile(path) as archive:
            dex=b''.join(archive.read(name) for name in archive.namelist() if name.endswith('.dex'))
            native=archive.read('lib/arm64-v8a/libxrbodyfaceeyesocial.so')
            if not all(token in dex for token in (b'G1NpcVoice',b'AudioRecord',b'AudioTrack',b'npc_lan.json',b'X-G1-Voice-Token',b'G1VoiceTurnDetector',b'G1VoiceEchoGuard',b'X-Reply-Generation',b'G1GazeTalkGate',b'stop_before_talk')):
                raise ValueError('Missing Java microphone/playback transport')
            if not all(token in native for token in (b'g1NpcAction',b'g1NpcStatus',b'NPC TALK',b'SEND NOW')):
                raise ValueError('Missing native voice menu/JNI hooks')
            if 'res/xml/g1_npc_network.xml' not in archive.namelist():
                raise ValueError('Missing loopback network policy')
    except (OSError,KeyError,ValueError,BadZipFile) as error:
        raise ValueError(f'APK has no native NPC voice: {path}. Build with sh handshake/build_quest_voice.sh') from error
