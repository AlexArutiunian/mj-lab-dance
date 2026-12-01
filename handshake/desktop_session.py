"""Browser host + the same local-first NPC brain used by the Quest launcher."""
import os,signal,subprocess,sys,time
from pathlib import Path
from .launch_session import ROOT,npc_voice_settings,npc_voice_command,start_npc_transports


def main():
    env=os.environ.copy();enabled=npc_voice_settings(env);env['G1_NPC_CHAT']='1' if enabled else '0'
    children=[];logs=[]
    def interrupted(*args):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    try:
        if enabled:
            start_npc_transports(env)
            cmd=npc_voice_command(env)
            if cmd is not None:
                folder=ROOT/'handshake_runs/desktop_sessions'/time.strftime('%Y%m%d-%H%M%S');folder.mkdir(parents=True,exist_ok=True)
                log=(folder/'npc-voice.log').open('w');logs.append(log)
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children.append(child);print('Локальный мозг NPC: запускается. Лог:',folder/'npc-voice.log',flush=True)
            else:print('NPC: использую уже запущенный сервер мира; завершать его при выходе не буду.',flush=True)
        world=subprocess.Popen([sys.executable,'-u','-m','handshake.physical_live',*sys.argv[1:]],cwd=ROOT,env=env,start_new_session=True)
        children.append(world)
        code=world.wait()
        if code:raise SystemExit(code)
    except KeyboardInterrupt:print('\nОстанавливаю браузерную сессию…',flush=True)
    finally:
        for child in reversed(children):
            if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        for child in children:
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        for log in logs:log.close()
if __name__=='__main__':main()
