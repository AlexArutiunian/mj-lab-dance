"""Local Quest + D415 session supervisor. Run with sh run.sh."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = 'com.oculus.xrsamples.xrbodyfaceeyesocial'


def npc_voice_settings(environ):
    """The native app and physics opt in together; plain --check has no side effects."""
    return (environ.get('G1_WORLD', 'district') == 'district'
            and environ.get('G1_CROWD', '1') == '1'
            and environ.get('G1_NPC_CHAT', '1') == '1')


def npc_voice_command(environ):
    """Remote .109 by default; local worker only with an explicit developer override."""
    if environ.get('G1_NPC_SERVER','192.168.0.109')!='local':
        return None  # Remote deployment owns speech/brain workers; never spawn them on the laptop.
    import json
    from urllib.request import build_opener, ProxyHandler
    from urllib.error import URLError
    try:
        with build_opener(ProxyHandler({})).open('http://127.0.0.1:8791/api/state', timeout=1) as response:
            state = json.load(response)
        if not isinstance(state.get('world'), dict):
            raise RuntimeError('NPC server :8791 is a stand-alone workbench. Restart only g1-npc-voice with --world before launching.')
        if int(environ.get('G1_DESKTOP_PLAYERS','0'))>0 and not state.get('desktop_observers'):
            raise RuntimeError('NPC server needs the desktop-observer update. Restart only g1-npc-voice, not the physical world.')
        return None
    except (URLError, TimeoutError, OSError):
        pass
    command = ['/usr/bin/python3', '-u', '-m', 'handshake.npc_voice_server', '--world', '--port', '8791',
               '--voice-url', environ.get('G1_NPC_VOICE_URL', 'http://127.0.0.1:18092'),
               '--llm-url', environ.get('G1_NPC_LLM_URL', 'http://127.0.0.1:18089')]
    if environ.get('G1_NPC_MODEL'):
        command += ['--model', environ['G1_NPC_MODEL']]
    if environ.get('G1_NPC_ENABLE_CLOUD', '0') == '1':
        key_file = environ.get('G1_NPC_KEY_FILE')
        if not key_file:
            raise RuntimeError('Explicit cloud opt-in requires G1_NPC_KEY_FILE outside Git')
        command += ['--enable-cloud', '--key-file', key_file]
    return command


def start_npc_transports(environ):
    if environ.get('G1_NPC_SERVER','192.168.0.109')!='local':
        subprocess.run(['systemctl','--user','start','g1-npc-wifi-transport.service','g1-npc-world-relay.service'],capture_output=True,timeout=10)


def npc_lan_command(config):
    if config.get('remote'):return None
    import json
    from urllib.request import build_opener,ProxyHandler,Request
    from urllib.error import URLError
    try:
        request=Request(f"http://{config['host']}:{config['port']}/health",headers={'X-G1-Voice-Token':config['token']})
        with build_opener(ProxyHandler({})).open(request,timeout=1) as response:state=json.load(response)
        if state.get('service')!='g1-npc-lan' or state.get('quest')!=config['quest']:
            raise RuntimeError('NPC LAN port is occupied by a different service')
        return None
    except (URLError,TimeoutError,OSError):
        return ['/usr/bin/python3','-u','-m','handshake.npc_lan','--quest-host',config['quest']]


def adb(*args, timeout=12):
    return subprocess.run(['adb', *args], capture_output=True, text=True, timeout=timeout)


def quest_serial(serials,host):
    """Use the attached cable for management instead of a slower Wi-Fi transport."""
    return next((s for s in serials if ':' not in s),None) or (host+':5555' if host+':5555' in serials else next(iter(serials),None))


def open_quest(serial):
    """Request startup without waiting for an XR frame (the HMD may be asleep).

    A delayed client must never tear down the shared world and browser clients.
    """
    try:
        result=adb('-s',serial,'shell','am','start','-a','android.intent.action.MAIN','-c','org.khronos.openxr.intent.category.IMMERSIVE_HMD','-n',PACKAGE+'/.MainActivity',timeout=20)
        if result.returncode or 'Error' in result.stdout:
            print('Quest: команда открытия не принята; мир продолжает работать. '+(result.stdout+result.stderr).strip(),flush=True)
            return False
        return True
    except subprocess.TimeoutExpired:
        try:
            result=adb('-s',serial,'shell','pidof',PACKAGE,timeout=4)
            if result.returncode==0 and result.stdout.strip():
                print('Quest уже запустил приложение; ADB не дождался ответа.',flush=True)
                return True
        except subprocess.TimeoutExpired:pass
        print('Quest пока не подтвердил открытие. Мир и ПК-клиенты продолжают работать; разбуди шлем и открой G1Teleop.',flush=True)
        return False



def camera_available(python):
    """Probe devices without loading any pose models or opening a stream."""
    try:
        result=subprocess.run([python,'-c',
            'import pyrealsense2 as rs; raise SystemExit(0 if len(rs.context().query_devices()) else 1)'],
            capture_output=True,text=True,timeout=8)
    except (OSError,subprocess.TimeoutExpired):
        return False
    return result.returncode==0


def check_children(children,logs,camera_required,warned):
    for name,child in children:
        code=child.poll()
        if code is None:continue
        message=f'{name} завершился (код {code}). См. {logs / (name + ".log")}'
        if name in ('npc-voice','npc-lan','npc-relay'):
            if name not in warned:
                print('NPC-голос недоступен; физический мир продолжает работать. '+message,flush=True)
                warned.add(name)
            continue
        if name=='capture' and not camera_required:
            if name not in warned:
                print('Камера недоступна; продолжаю ходьбу/NPC без трекинга тела. '+message,flush=True)
                warned.add(name)
            continue
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description='Quest + D415: запуск всей сессии; Ctrl+C останавливает её.')
    parser.add_argument('--camera',choices=['auto','off','required'],default=os.environ.get('G1_CAMERA','auto'),help='auto: без D415 продолжить ходьбу/NPC; off: не запускать камеру; required: требовать камеру')
    parser.add_argument('--host', default='10.42.0.119', help='Wi-Fi адрес Quest')
    parser.add_argument('--spawn',type=float,nargs=3,metavar=('X','Y','YAW'),help='start the robot at a ground-plane position and yaw')
    parser.add_argument('--check', action='store_true', help='Проверить файлы без запуска GPU')
    args = parser.parse_args()
    voice_enabled = npc_voice_settings(os.environ)
    calibration=ROOT/'handshake_runs/selected_demo/selection.json'
    if not calibration.exists():calibration=Path.home()/'.cache/g1-world/session/calibration.json'
    paths = ['/home/al/.venvs/fab-l/bin/python', '/home/al/miniconda3/envs/tv/bin/python',
             '/home/al/Github/mj-lab-dance/dance_sim/.venv/bin/python',
             '/home/al/.venvs/instanthmr/bin/python',
             '/home/al/.cache/g1-world/assets/scenes/procthor-10k-train/train_3_ceiling.xml']
    if os.environ.get('G1_WORLD','district')=='district':
        from .district_assets import SLUGS,ROOT as ASSETS
        paths += [str(ASSETS/'mjcf'/slug/'model.xml') for slug in SLUGS]
        from .warehouse_assets import ROOT as WAREHOUSE,SLUGS as WAREHOUSE_SLUGS
        paths += [str(WAREHOUSE/'mjcf'/slug/'model.xml') for slug in WAREHOUSE_SLUGS]+[str(WAREHOUSE/'provenance.json')]
        paths += [str(Path.home()/f'.cache/g1-world/assets/scenes/procthor-10k-train/train_{i}_ceiling.xml') for i in (0,1,2)]
    if os.environ.get('G1_WORLD','district')=='district' and os.environ.get('G1_CROWD','1')=='1':
        paths += [str(Path.home()/'.cache/g1-world/crowd'/f) for f in ['boxing.npz','boxing.onnx','boxing.json']]
    if os.environ.get('G1_WORLD','district')=='district' and os.environ.get('G1_CROWD','1')=='1':
        from .extra_npcs import enabled,selected_residents
        from .prepare_npc_policies import ROOT as NPC_POLICIES
        if enabled():
            kinds=sorted({r.robot for r in selected_residents()}|{'go2'})
            paths += [str(NPC_POLICIES/kind/file) for kind in kinds for file in ('policy.pt','config.yaml')]
            paths += [str(NPC_POLICIES/'h1/robot.xml'),str(NPC_POLICIES/'lite3/robot.xml'),str(NPC_POLICIES/'go2_backflip/policy.onnx'),str(NPC_POLICIES/'go2_backflip/source.xml')]
            paths += [str(NPC_POLICIES/kind/'base.yaml') for kind in kinds if kind!='h1']
    if os.environ.get('G1_WORLD','district')=='district' and os.environ.get('G1_CROWD','1')=='1' and os.environ.get('G1_MICRODUCK','0')=='1':
        from .prepare_microduck import ROOT as DUCK_ROOT,EXPECTED
        paths += [str(DUCK_ROOT/name) for name in EXPECTED]
    if os.environ.get('G1_WORLD','district')=='district' and os.environ.get('G1_CROWD','1')=='1' and os.environ.get('G1_MOVES_NPCS','0')=='1':
        from .prepare_g1_moves import ROOT as MOVES_ROOT,FILES
        paths += [str(MOVES_ROOT/name) for name in FILES]
    if os.environ.get('G1_OMNIXTREME_NPC','0')=='1':
        from .prepare_omnixtreme import ROOT as OMNI_ROOT,FILES as OMNI_FILES
        paths += [str(OMNI_ROOT/name) for name in OMNI_FILES]
    paths.append(str(calibration))
    if os.environ.get('G1_HUSKY_NPC','0')=='1':
        from .prepare_husky import ROOT as HUSKY_ROOT,FILES as HUSKY_FILES
        paths += [str(HUSKY_ROOT/name) for name in HUSKY_FILES]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit('Не найдены зависимости. Ассеты: bash handshake/prepare_district.sh; политики NPC: python3 -m handshake.prepare_npc_policies; Microduck: python3 -m handshake.prepare_microduck; G1 Moves: python3 -m handshake.prepare_g1_moves; HUSKY: python3 -m handshake.prepare_husky; OmniXtreme: python3 -m handshake.prepare_omnixtreme\n' + '\n'.join(missing))
    dependency=subprocess.run([paths[0],'-c','import pathfinding'],capture_output=True,text=True)
    if dependency.returncode:
        raise SystemExit('Нужна зависимость автопилота: /home/al/.venvs/fab-l/bin/python -m pip install -r handshake/requirements-autopilot.txt')
    apk = ROOT / 'handshake_runs/checkpoints/20261129-quest-menu/G1Teleop.apk'
    latest_apk=ROOT/'handshake_runs/checkpoints/20261130-video-reconnect/G1Teleop.apk'
    if latest_apk.exists():apk=latest_apk
    if os.environ.get('G1_WORLD','district')=='district':
        apk=ROOT/'handshake_runs/checkpoints/20261201-district-layout/G1Teleop.apk'
        if voice_enabled:
            apk=ROOT/'handshake_runs/checkpoints/20261201-npc-voice/G1Teleop.apk'
            if not apk.exists():raise SystemExit('Нужен APK с нативным NPC-голосом: sh handshake/build_quest_voice.sh. Для старого APK: G1_NPC_CHAT=0 sh run.sh')
        if not apk.exists():raise SystemExit('Нужен APK с выбором районов: sh handshake/build_quest_dashboard.sh')
    if apk.exists():
        from .quest_apk import validate_dashboard_apk
        validate_dashboard_apk(apk)
        if voice_enabled:
            from .quest_apk import validate_npc_voice_apk
            validate_npc_voice_apk(apk)
    if args.check:
        print('Файлы окружений и сцены найдены. GPU не запускалась.')
        return
    use_camera=args.camera!='off' and camera_available(paths[0])
    if args.camera=='required' and not use_camera:
        raise SystemExit('D415 не найдена. Подключи её или запусти sh run.sh --camera off.')
    lock = open('/tmp/g1-quest-session.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Сессия уже запущена. Останови её через Ctrl+C в первом терминале.')
    devices = adb('devices').stdout.splitlines()[1:]
    serials = [line.split()[0] for line in devices if '\tdevice' in line]
    usb = next((s for s in serials if ':' not in s), None)
    if usb:
        # Enable wireless ADB while USB is available, so video survives unplugging.
        adb('-s', usb, 'tcpip', '5555')
        time.sleep(2)
    adb('connect', args.host + ':5555')
    devices = adb('devices').stdout.splitlines()[1:]
    serials = [line.split()[0] for line in devices if '\tdevice' in line]
    serial = quest_serial(serials,args.host)
    if serial is None:
        raise SystemExit('Quest не найден. Включи его, подключи USB и разреши USB debugging. Затем повтори sh run.sh.')
    # Update the native app when the local checkpoint APK changes, not each launch.
    import hashlib
    marker = '/data/local/tmp/g1-teleop-apk.sha256'
    result = adb('-s', serial, 'shell', 'pm', 'path', PACKAGE)
    installed = 'package:' in result.stdout
    if apk.exists():
        digest = hashlib.sha256(apk.read_bytes()).hexdigest()
        remote = adb('-s', serial, 'shell', 'cat', marker).stdout.strip() if installed else ''
        if remote != digest:
            print('Обновляю G1Teleop на Quest…', flush=True)
            result = adb('-s', serial, 'install', '-r', str(apk), timeout=90)
            if result.returncode or 'Success' not in result.stdout:
                raise SystemExit(result.stdout + result.stderr)
            adb('-s', serial, 'shell', 'mkdir', '-p', marker.rsplit('/', 1)[0])
            adb('-s', serial, 'shell', 'sh', '-c', "'echo " + digest + ' > ' + marker + "'")
    elif not installed:
        raise SystemExit('Приложение G1Teleop не установлено; резервный APK не найден.')
    voice_lan_config=None
    if voice_enabled:
        from .npc_lan import prepare_config,pair_quest,CONFIG
        import json
        if os.environ.get('G1_NPC_SERVER','192.168.0.109')=='local':
            voice_lan_config=prepare_config(args.host)
        else:
            try:voice_lan_config=json.loads(CONFIG.read_text())
            except (OSError,ValueError):raise SystemExit('Нужно однократно настроить NPC voice на .109; локальная тяжёлая модель автоматически не запускается.')
            if not voice_lan_config.get('remote') or voice_lan_config.get('server',voice_lan_config.get('host'))!=os.environ.get('G1_NPC_SERVER','192.168.0.109'):
                raise SystemExit('NPC pairing должен указывать на выбранный удалённый сервер.')
            start_npc_transports(os.environ)
        try:
            pair_quest(serial,voice_lan_config)
            print('NPC-голос: Wi-Fi до сервера .109; на ноутбуке только транспорт. ADB нужен для установки/сопряжения.',flush=True)
        except (RuntimeError,subprocess.TimeoutExpired):
            print('Не удалось обновить Wi-Fi сопряжение NPC. Мир продолжит работу; в шлеме будет виден статус голоса.',flush=True)
    logs = ROOT / 'handshake_runs' / 'sessions' / time.strftime('%Y%m%d-%H%M%S')
    logs.mkdir(parents=True)
    env = os.environ.copy()
    env['G1_QUEST_SERIAL'] = serial
    env['G1_NPC_CHAT'] = '1' if voice_enabled else '0'
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env.setdefault(key,'1')
    env.setdefault('DISPLAY', ':0')
    env.setdefault('XAUTHORITY', '/run/user/1000/gdm/Xauthority')
    env.setdefault('MUJOCO_GL', 'egl')
    env["G1_QUEST_BUFFER_PORT"]="10087"
    gmr_env = env.copy()
    gmr_env['PYTHONPATH'] = '/home/al/Github/neurohumanoid_RL_retargeting_g1/retargeting/GMR:' + str(ROOT)
    commands = [
        ("quest-tracking", [paths[0], "-u", "-m", "handshake.quest_tracking_hub", "--quest-host", args.host], env),
        ("quest-arms", [paths[1], "-u", "-m", "handshake.quest_upper_live"], env),
        ('sorter', [paths[1], '-u', '-m', 'handshake.sorter_live', '--full-body', '--stabilize', '--workspace', 'fullbody', '--calibration',str(calibration), '--input-port', '15559', '--output-port', '15561'], env),
        ('fullbody', [paths[2], '-u', '-m', 'handshake.fullbody_live', '--calibration',str(calibration), '--physics', '--stabilize', '--feet-orientation'], gmr_env),
        ('world', ['bash', 'handshake/run_world.sh'] + (['--spawn',*map(str,args.spawn)] if args.spawn is not None else []), env),
        ('capture', ['bash', 'handshake/run_fab_l.sh'], env),
        ('quest-main', ['bash', 'handshake/run_quest_wifi.sh', args.host], env),
        ('quest-fpv', ['bash', 'handshake/run_quest_fpv.sh', args.host], env),
        ('map', [paths[3], '-u', '-m', 'handshake.map_server', '--quest-feed', '--quest-host',args.host,'--metadata-only'] + (['--small'] if os.environ.get('G1_WORLD')=='small' else []), env),
        ('quest-map', ['bash', 'handshake/run_quest_map.sh', args.host], env),
    ]
    if not use_camera:commands=[row for row in commands if row[0]!='capture']
    if voice_enabled:
        try:
            voice_command = npc_voice_command(env)
        except (RuntimeError, ValueError) as error:
            print('NPC-голос не подключён; запускаю мир без диалога. '+str(error),flush=True)
            voice_command = None
        if voice_command:
            commands.insert(0, ('npc-voice', voice_command, env))
        if voice_lan_config:
            lan_command=npc_lan_command(voice_lan_config)
            if lan_command:commands.insert(1,('npc-lan',lan_command,env))
            if voice_lan_config.get('remote'):
                relay_running=subprocess.run(['systemctl','--user','is-active','--quiet','g1-npc-world-relay.service']).returncode==0
                if not relay_running:commands.insert(1,('npc-relay',['/usr/bin/python3','-u','-m','handshake.npc_ipc_relay','--ssh-target','alpc@'+voice_lan_config.get('server',voice_lan_config['host'])],env))
    children = []
    warned=set()
    files = []
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    print('Запускаю сессию. Логи:', logs)
    print('Quest — в Wi-Fi сети ноутбука. '+('D415 обнаружена.' if use_camera else 'Без D415: ходьба, NPC и руки Quest (X / CARRY) доступны; POSE ног/тела требует камеры.'))
    try:
        for name, cmd, child_env in commands:
            out = open(logs / (name + '.log'), 'w')
            files.append(out)
            child = subprocess.Popen(cmd, cwd=ROOT, env=child_env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((name, child))
        launched=open_quest(serial)
        print(('Команда открытия Quest отправлена. ' if launched else 'Ожидаю Quest; сессия остаётся запущенной. ')+'Загрузка моделей занимает некоторое время. Старт на паузе: A / RESUME. X: руки NORMAL/CARRY. Остановка: Ctrl+C.')
        world_output=open(logs/'world.log','r');files.append(world_output)
        if int(env.get('G1_DESKTOP_PLAYERS','0'))>0:
            print('Ссылки для ПК появятся здесь после подготовки мира.',flush=True)
        while True:
            check_children(children,logs,args.camera=='required',warned)
            for line in world_output:
                if line.startswith('LAN ('):print('Вход с ПК: '+line.split(': ',1)[1].strip(),flush=True)
                elif line.startswith('G1 Moves:'):print(line.strip(),flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print('\nОстанавливаю сессию…')
    finally:
        for _, child in children:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 8
        for _, child in children:
            try:
                child.wait(timeout=max(.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            adb('-s', serial, 'shell', 'am', 'force-stop', PACKAGE, timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for out in files:
            out.close()
        print('Сессия остановлена, GPU освобождена.')


if __name__ == '__main__':
    main()
