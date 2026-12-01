"""Local Leaflet map + optional CPU screenshot feed for the Quest map panel."""
from pathlib import Path
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import argparse
import io
import json
import signal
import os
import subprocess
import threading
import time
import socket
import struct
from .map_features import build_features

WEB=Path(__file__).with_name('map_web')


def read_state(path):
    try:
        raw=json.loads(Path(path).read_text());age=time.monotonic()-float(raw['timestamp'])
        pose=raw.get('pose_xy');heading=raw.get('heading_rad')
        import math
        valid=isinstance(pose,list) and len(pose)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in pose)
        valid=valid and isinstance(heading,(int,float)) and math.isfinite(heading)
        fresh=bool(valid and -.1<=age<4)
        return dict(pose_xy=pose if fresh else None,heading_rad=heading if fresh else None,fresh=fresh,paused=raw.get('paused'),fallen=raw.get('fallen',False),navigation_mode=raw.get('navigation_mode'),carry_mode=raw.get('carry_mode',False),autopilot=raw.get('autopilot',dict(enabled=False)),
                    crowd=raw.get('crowd') if fresh else None,reason='' if fresh else ('Позиция устарела' if valid else 'Позиция появится после следующего запуска симуляции'))
    except (OSError,ValueError,KeyError,TypeError):
        return dict(fresh=False,pose_xy=None,heading_rad=None,reason='Симуляция не запущена')


def create_server(port,features,status,physics_port=15562):
    from .navigation_targets import targets
    features=dict(features,navigation_targets=targets(features))
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*a,**kw):super().__init__(*a,directory=str(WEB),**kw)
        def log_message(self,*args):pass
        def do_POST(self):
            # Only same-origin JSON commands on the loopback map service.
            origin=self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
                self.send_error(403);return
            if self.headers.get_content_type()!='application/json':self.send_error(415);return
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=1024:raise ValueError('Некорректный размер команды')
                payload=json.loads(self.rfile.read(length));state=read_state(status)
                from .autopilot_protocol import goal_packet,stop_packet
                if self.path=='/stop':packet=stop_packet()
                elif self.path=='/goal':
                    if not state.get('fresh') or not state.get('autopilot',{}).get('enabled'):
                        raise ValueError('Автопилот недоступен: нужен обновлённый процесс симуляции')
                    goal=payload['goal']
                    if not isinstance(goal,list) or len(goal)!=2:raise ValueError('Некорректная цель')
                    packet=goal_packet(float(goal[0]),float(goal[1]))
                else:self.send_error(404);return
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:
                    for _ in range(3):sender.sendto(packet,('127.0.0.1',physics_port))
                result={'accepted':True,'request_id':struct.unpack_from('<Q',packet,4)[0]};code=202
            except (ValueError,TypeError,KeyError) as error:
                result={'accepted':False,'error':str(error)};code=400
            raw=json.dumps(result,ensure_ascii=False).encode()
            self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            endpoint=self.path.split('?')[0]
            if endpoint in ('/features.json','/state.json'):
                payload=features if endpoint=='/features.json' else read_state(status)
                data=json.dumps(payload,ensure_ascii=False).encode()
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            else:super().do_GET()
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def map_target_packet(items):
    items=items[:16];out=bytearray(struct.pack('<4sI',b'G1MA',len(items)))
    for item in items:
        out+=struct.pack('<I6f24s',item['index'],*item['rect'],*item['goal'],item['caption'].encode('ascii')[:23].ljust(24,b'\0'))
    return bytes(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8766);parser.add_argument('--small',action='store_true')
    parser.add_argument('--physics-port',type=int,default=15562)
    parser.add_argument('--status',type=Path,default=Path('/tmp/g1_physics_live.json'))
    parser.add_argument('--quest-feed',action='store_true');parser.add_argument('--seconds',type=float,default=0)
    parser.add_argument('--parent-pid',type=int,help='Stop this auxiliary map when the existing session exits')
    parser.add_argument('--quest-host',help='Quest host for gaze target metadata and optional sender')
    parser.add_argument('--metadata-only',action='store_true',help='Sender is managed by the session launcher')
    args=parser.parse_args();features=build_features(district=not args.small)
    server=create_server(args.port,features,args.status,args.physics_port);stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    print(f'Карта: http://127.0.0.1:{args.port}/',flush=True)
    begin=time.monotonic();sender=None
    map_choices=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);map_choices.bind(('127.0.0.1',15564));map_choices.setblocking(False)
    def active():
        if args.parent_pid and not Path(f'/proc/{args.parent_pid}').exists():return False
        return not stop.is_set() and (not args.seconds or time.monotonic()-begin<args.seconds)
    try:
        if args.quest_host and not args.metadata_only:sender=subprocess.Popen(['bash',str(Path(__file__).with_name('run_quest_map.sh')),args.quest_host],start_new_session=True)
        if args.quest_feed:
            from playwright.sync_api import sync_playwright,Error as BrowserError
            from PIL import Image
            import numpy as np
            from .frame_transport import FrameWriter
            with sync_playwright() as playwright:
                browser=playwright.chromium.launch(channel='chrome',headless=True,args=['--disable-gpu'])
                try:
                    page=browser.new_page(viewport=dict(width=900,height=1100),device_scale_factor=1)
                    page.goto(f'http://127.0.0.1:{args.port}/?panel=1');page.wait_for_function('window.mapReady===true')
                    writer=FrameWriter(1100,900,name='g1_district_map_rgb');html_stamp=(WEB/'index.html').stat().st_mtime_ns
                    try:
                        while active():
                            tick=time.monotonic()
                            choice=None
                            while True:
                                try:packet,_=map_choices.recvfrom(32)
                                except BlockingIOError:break
                                if len(packet)==8 and packet[:4]==b'G1MD':
                                    value=struct.unpack_from('<I',packet,4)[0]
                                    if value<=3:choice=value
                            if choice is not None:page.evaluate('index=>window.g1SelectDistrictByIndex(index)',choice)
                            stamp=(WEB/'index.html').stat().st_mtime_ns
                            if stamp!=html_stamp:
                                try:
                                    page.reload();page.wait_for_function('window.mapReady===true',timeout=2000);html_stamp=stamp
                                except BrowserError as error:
                                    print('Map reload deferred:',error,flush=True)
                                    if args.quest_host:
                                        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as meta:meta.sendto(map_target_packet([]),(args.quest_host,10088))
                                    stop.wait(.5)
                                    continue
                            if args.quest_host:
                                state=read_state(args.status)
                                data=page.evaluate('window.g1MapTargets ? window.g1MapTargets() : []')
                                navigable=state.get('fresh') and state.get('autopilot',{}).get('enabled') and not state.get('fallen') and state.get('navigation_mode') in (1,2) and not state.get('carry_mode')
                                if not navigable:data=[row for row in data if row['index']>=1000]
                                packet=map_target_packet(data)
                                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as meta:meta.sendto(packet,(args.quest_host,10088))
                            raw=page.screenshot(type='png');writer.write(np.asarray(Image.open(io.BytesIO(raw)).convert('RGB')))
                            stop.wait(max(0,.5-(time.monotonic()-tick)))
                    finally:writer.close()
                finally:browser.close()
        else:
            while active() and not stop.wait(.5):
                if args.seconds and time.monotonic()-begin>=args.seconds:break
    finally:
        map_choices.close()
        if sender is not None:
            try:os.killpg(sender.pid,signal.SIGTERM);sender.wait(timeout=3)
            except (ProcessLookupError,subprocess.TimeoutExpired):pass
        server.shutdown();server.server_close();worker.join(timeout=2)


if __name__=='__main__':main()
