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
        return dict(pose_xy=pose if fresh else None,heading_rad=heading if fresh else None,fresh=fresh,paused=raw.get('paused'),
                    reason='' if fresh else ('Позиция устарела' if valid else 'Позиция появится после следующего запуска симуляции'))
    except (OSError,ValueError,KeyError,TypeError):
        return dict(fresh=False,pose_xy=None,heading_rad=None,reason='Симуляция не запущена')


def create_server(port,features,status):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*a,**kw):super().__init__(*a,directory=str(WEB),**kw)
        def log_message(self,*args):pass
        def do_GET(self):
            endpoint=self.path.split('?')[0]
            if endpoint in ('/features.json','/state.json'):
                payload=features if endpoint=='/features.json' else read_state(status)
                data=json.dumps(payload,ensure_ascii=False).encode()
                self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            else:super().do_GET()
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8766);parser.add_argument('--small',action='store_true')
    parser.add_argument('--status',type=Path,default=Path('/tmp/g1_physics_live.json'))
    parser.add_argument('--quest-feed',action='store_true');parser.add_argument('--seconds',type=float,default=0)
    parser.add_argument('--parent-pid',type=int,help='Stop this auxiliary map when the existing session exits')
    parser.add_argument('--quest-host',help='Also run the map sender, for attaching to an already running session')
    args=parser.parse_args();features=build_features(district=not args.small)
    server=create_server(args.port,features,args.status);stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    print(f'Карта: http://127.0.0.1:{args.port}/',flush=True)
    begin=time.monotonic();sender=None
    def active():
        if args.parent_pid and not Path(f'/proc/{args.parent_pid}').exists():return False
        return not stop.is_set() and (not args.seconds or time.monotonic()-begin<args.seconds)
    try:
        if args.quest_host:sender=subprocess.Popen(['bash',str(Path(__file__).with_name('run_quest_map.sh')),args.quest_host],start_new_session=True)
        if args.quest_feed:
            from playwright.sync_api import sync_playwright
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
                            stamp=(WEB/'index.html').stat().st_mtime_ns
                            if stamp!=html_stamp:
                                page.reload();page.wait_for_function('window.mapReady===true');html_stamp=stamp
                            raw=page.screenshot(type='png');writer.write(np.asarray(Image.open(io.BytesIO(raw)).convert('RGB')))
                            stop.wait(max(0,.5-(time.monotonic()-tick)))
                    finally:writer.close()
                finally:browser.close()
        else:
            while active() and not stop.wait(.5):
                if args.seconds and time.monotonic()-begin>=args.seconds:break
    finally:
        if sender is not None:
            try:os.killpg(sender.pid,signal.SIGTERM);sender.wait(timeout=3)
            except (ProcessLookupError,subprocess.TimeoutExpired):pass
        server.shutdown();server.server_close();worker.join(timeout=2)


if __name__=='__main__':main()
