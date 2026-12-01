"""Prepare OBS; broadcasting starts only with explicit --start-streaming."""
import configparser
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
SCENES = [('FPV + панели', '/'), ('FPV полный экран', '/fpv'), ('Человек и робот', '/compare')]


def prepare(base):
    base = Path(base)
    profile = base / 'basic/profiles/G1_YouTube'
    profile.mkdir(parents=True, exist_ok=True)
    ini = profile / 'basic.ini'
    if not ini.exists():
        ini.write_text('''[General]
Name=G1 YouTube
[Video]
BaseCX=1920
BaseCY=1080
OutputCX=1280
OutputCY=720
FPSType=0
FPSCommon=30
ScaleType=bicubic
ColorFormat=NV12
ColorSpace=709
ColorRange=Partial
[Output]
Mode=Simple
Reconnect=true
DynamicBitrate=true
RetryDelay=2
MaxRetries=25
[SimpleOutput]
StreamEncoder=nvenc
VBitrate=2000
ABitrate=160
UseAdvanced=true
NVENCPreset2=p4
StreamAudioEncoder=aac
RecAudioEncoder=aac
RecEncoder=nvenc
RecQuality=Small
RecFormat2=mkv
RecRB=false
[Audio]
SampleRate=48000
ChannelSetup=Stereo
''')
    service = profile / 'service.json'
    if not service.exists():
        service.write_text(json.dumps({'type': 'rtmp_common', 'settings': {'service': 'YouTube - RTMPS', 'server': 'rtmps://a.rtmps.youtube.com:443/live2', 'key': ''}}))
        service.chmod(0o600)
    collection = base / 'basic/scenes/G1_Live.json'
    collection.parent.mkdir(parents=True, exist_ok=True)
    if not collection.exists():
        sources = []
        for title, route in SCENES:
            name = 'G1 / ' + title
            uid = str(uuid.uuid5(uuid.NAMESPACE_URL, 'g1-obs/' + route))
            common = dict(mixers=0, sync=0, flags=0, volume=1., balance=.5, enabled=True, muted=False, hotkeys={}, private_settings={})
            sources.append(dict(common, name=name, uuid=uid, id='browser_source', versioned_id='browser_source', settings=dict(url='http://127.0.0.1:8770' + route, width=1920, height=1080, fps=30, fps_custom=True, shutdown=True, restart_when_active=False, css='body { margin: 0; overflow: hidden; }')))
            item = dict(name=name, source_uuid=uid, visible=True, locked=True, rot=0., pos={'x': 0., 'y': 0.}, scale={'x': 1., 'y': 1.}, align=5, bounds_type=0, bounds_align=0, bounds={'x': 0., 'y': 0.}, crop_left=0, crop_top=0, crop_right=0, crop_bottom=0, id=1, scale_filter='disable', blend_method='default', blend_type='normal', private_settings={})
            sources.append(dict(common, name=title, uuid=str(uuid.uuid5(uuid.NAMESPACE_URL, title)), id='scene', versioned_id='scene', settings={'id_counter': 1, 'custom_size': False, 'items': [item]}))
        collection.write_text(json.dumps(dict(name='G1 Live', current_scene=SCENES[0][0], current_program_scene=SCENES[0][0], scene_order=[{'name': s[0]} for s in SCENES], sources=sources, groups=[], transitions=[], quick_transitions=[], saved_projectors=[], current_transition='Fade', transition_duration=300, preview_locked=True, resolution={'x': 1920, 'y': 1080}), ensure_ascii=False, indent=2))
    global_ini = base / 'global.ini'
    config = configparser.ConfigParser(interpolation=None, strict=False)
    config.optionxform = str
    if global_ini.exists():
        config.read(global_ini)
        backup = base / 'global.ini.before-g1-obs'
        if not backup.exists():
            shutil.copy2(global_ini, backup)
    if not config.has_section('BasicWindow'):
        config.add_section('BasicWindow')
    for key in ('RecordWhenStreaming', 'KeepRecordingWhenStreamStops', 'ReplayBufferWhileStreaming', 'KeepReplayBufferStreamStops'):
        config.set('BasicWindow', key, 'false')
    with global_ini.open('w') as stream:
        config.write(stream, space_around_delimiters=False)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-streaming',action='store_true',help='Start the configured broadcast; recording remains off')
    args=parser.parse_args()
    if subprocess.run(['pgrep', '-x', 'obs'], stdout=subprocess.DEVNULL).returncode == 0:
        raise SystemExit('OBS уже открыт. Закрой его перед запуском stream.sh; настройки работающего OBS не изменялись.')
    prepare(Path.home() / '.config/obs-studio')
    python = Path.home() / '.venvs/fab-l/bin/python'
    relay = None
    tunnel = None
    audio = None
    service_path = Path.home() / '.config/obs-studio/basic/profiles/G1_YouTube/service.json'
    service = json.loads(service_path.read_text())
    if service.get('settings', {}).get('server') == 'rtmp://127.0.0.1:19350/live2':
        try:
            with socket.create_connection(('127.0.0.1', 19350), timeout=1):
                pass
        except OSError:
            tunnel = subprocess.Popen([os.sys.executable, '-m', 'handshake.stream_tunnel'], cwd=ROOT)
            time.sleep(.3)
            if tunnel.poll() is not None:
                raise SystemExit('Не удалось открыть локальный туннель YouTube')
    try:
        try:
            with urllib.request.urlopen('http://127.0.0.1:8770/health', timeout=2) as response:
                if json.load(response).get('service') != 'g1-obs':
                    raise RuntimeError('Порт 8770 занят другим сервисом')
        except OSError:
            relay = subprocess.Popen([str(python), '-m', 'handshake.obs_feeds'], cwd=ROOT)
            for _ in range(50):
                if relay.poll() is not None:
                    raise RuntimeError('Не удалось запустить источники OBS')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:8770/health', timeout=.2):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Источники OBS не ответили')
        env = os.environ.copy()
        env.setdefault('DISPLAY', ':0')
        from .obs_audio import enabled as audio_enabled
        if audio_enabled():audio=subprocess.Popen([os.sys.executable,'-u','-m','handshake.obs_audio','--run'],cwd=ROOT)
        subprocess.run(['obs', '--profile', 'G1 YouTube', '--collection', 'G1 Live', '--scene', SCENES[0][0], '--disable-shutdown-check'] + (['--startstreaming'] if args.start_streaming else []), env=env, check=True)
    finally:
        if audio is not None:
            audio.terminate()
            try:audio.wait(timeout=8)
            except subprocess.TimeoutExpired:audio.kill();audio.wait()
        if tunnel is not None:
            tunnel.terminate()
            tunnel.wait(timeout=5)
        if relay is not None:
            relay.terminate()
            relay.wait(timeout=5)


if __name__ == '__main__':
    main()
