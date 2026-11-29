"""Loopback-only, RAM-only image relay for OBS. Does not run models or record."""
import argparse,io,json,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import cv2
from PIL import Image,ImageDraw,ImageFont
from .frame_transport import FrameReader

WEB=Path(__file__).with_name('stream_web')
FEEDS={
 'fpv':('g1_world_fpv','Вид от первого лица','/tmp/g1_physics_live.json'),
 'robot':('g1_physics_xr_rgb','Робот в симуляции','/tmp/g1_physics_live.json'),
 'camera':('g1_d415_preview','Камера D415','/tmp/g1_d415_record_state.json'),
 'overview':('g1_fullbody_xr_rgb','Человек и робот','/tmp/g1_physics_live.json'),
 'map':('g1_district_map_rgb','Карта','/tmp/g1_physics_live.json'),
}

def fresh_state(path,now=None):
    try:
        state=json.loads(Path(path).read_text());age=(time.monotonic() if now is None else now)-float(state['timestamp'])
        return state if 0<=age<3 else None
    except (OSError,ValueError,KeyError,TypeError):return None

class Feed:
    def __init__(self,name,title,status,hold_last=False):
        self.reader=FrameReader(name);self.status=status;self.title=title;self.hold_last=hold_last;self.has_frame=False
        image=Image.new('RGB',(640,360),(14,23,35));draw=ImageDraw.Draw(image)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',25)
        draw.text((320,155),title,anchor='mm',font=font,fill=(194,209,225))
        draw.text((320,205),'Ожидание источника',anchor='mm',font=font,fill=(107,132,153))
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=85)
        self.placeholder=stream.getvalue();self.jpeg=self.placeholder;self.online=False;self.seq=0;self.last=0.;self.lock=threading.Condition();self.clients=0
    def publish(self,jpeg,online):
        with self.lock:self.jpeg=jpeg;self.online=online;self.seq+=1;self.lock.notify_all()
    def poll(self,now):
        if fresh_state(self.status,now) is None:
            if self.online:self.publish(self.jpeg if self.hold_last else self.placeholder,False)
            return
        frame=self.reader.read()
        if frame is not None:
            self.last=now
            # Encode each source once, shared by every OBS scene/client.
            if self.clients:
                ok,data=cv2.imencode('.jpg',cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,88])
                if ok:
                    self.has_frame=True;self.publish(data.tobytes(),True)
        elif self.online and now-self.last>(5 if self.hold_last else 2):self.publish(self.jpeg if self.hold_last else self.placeholder,False)
    def close(self):self.reader.close()

class Relay:
    def __init__(self):
        self.feeds={key:Feed(*values,hold_last=key=='camera') for key,values in FEEDS.items()};self.stop=threading.Event()
    def run(self,fps):
        while not self.stop.is_set():
            tick=time.monotonic()
            for feed in self.feeds.values():feed.poll(tick)
            self.stop.wait(max(.001,1/fps-(time.monotonic()-tick)))
    def state(self):
        state=fresh_state('/tmp/g1_physics_live.json') or {}
        return dict(service='g1-obs',online=bool(state),paused=state.get('paused'),mode=state.get('state'),speed=state.get('speed_m_s',0),realtime_factor=state.get('realtime_factor'),
                    navigation=state.get('autopilot',{}).get('message'),feeds={key:dict(online=f.online,title=f.title,has_frame=f.has_frame) for key,f in self.feeds.items()})

def create_server(port,relay):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,data,kind):
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            endpoint=self.path.split('?')[0]
            if endpoint in ('/status.json','/health'):
                self.send(json.dumps(relay.state(),ensure_ascii=False).encode(),'application/json; charset=utf-8');return
            if endpoint.startswith('/mjpeg/'):
                feed=relay.feeds.get(endpoint.removeprefix('/mjpeg/'))
                if feed is None:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame');self.send_header('Cache-Control','no-store');self.end_headers()
                seq=-1
                with feed.lock:feed.clients+=1
                try:
                    while not relay.stop.is_set():
                        with feed.lock:
                            if seq==feed.seq:feed.lock.wait(timeout=1)
                            jpeg=feed.jpeg;seq=feed.seq
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(jpeg)).encode()+b'\r\n\r\n'+jpeg+b'\r\n');self.wfile.flush()
                except (BrokenPipeError,ConnectionResetError,OSError):pass
                finally:
                    with feed.lock:feed.clients-=1
                return
            if endpoint in ('/','/fpv','/compare'):
                self.send((WEB/'index.html').read_bytes(),'text/html; charset=utf-8');return
            self.send_error(404)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.daemon_threads=True;return server

def main():
    import signal
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8770);p.add_argument('--fps',type=int,default=20);a=p.parse_args()
    relay=Relay();server=create_server(a.port,relay)
    signal.signal(signal.SIGTERM,lambda *_:relay.stop.set());signal.signal(signal.SIGINT,lambda *_:relay.stop.set())
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    print(f'G1 OBS preview: http://127.0.0.1:{server.server_port}/ (no recording)',flush=True)
    try:relay.run(max(1,min(a.fps,30)))
    finally:
        relay.stop.set();server.shutdown();server.server_close();worker.join(2)
        for feed in relay.feeds.values():feed.close()
if __name__=='__main__':main()
