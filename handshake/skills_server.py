"""Local gallery: loads off-thread, explicit actor reset applied by physics owner."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json,threading
from urllib.parse import urlsplit
from .g1_moves_npc import CATALOG,CLIPS

class SkillsServer:
    def __init__(self,moves,port=8792,omni=None):
        page=Path(__file__).with_name('skills_gallery.html').read_bytes()
        qualified=json.loads(Path(__file__).with_name('g1_moves_qualification.json').read_text())['clips']
        actors=[dict(id=c.name,category=CLIPS[c.clip][0],clip=c.clip) for c in moves.rows]
        catalog=dict(actors=actors,clips=[dict(row,qualification=qualified[row['clip']]) for row in CATALOG['clips']])
        selection={'omni':False}
        if omni is not None:
            actors.append(dict(id='omni_acrobat',category='acrobatics',clip='omni_public_149s'))
            catalog['clips'].append(dict(clip='omni_public_149s',name='OmniXtreme · опубликованное выступление',category='acrobatics',frames=7468,
                                         qualification=dict(loop_ok=False,full_clip_ok=True)))
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def reply(self,status,data,mime='application/json'):
                self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
            def do_GET(self):
                try:
                    if self.path=='/':self.reply(200,page,'text/html; charset=utf-8')
                    elif self.path=='/catalog':self.reply(200,json.dumps(catalog).encode())
                    elif self.path=='/status':self.reply(200,json.dumps(omni.menu_state.copy() if selection['omni'] else moves.menu_status()).encode())
                    else:self.reply(404,b'{}')
                except (BrokenPipeError,ConnectionResetError):pass
            def do_POST(self):
                try:
                    self.connection.settimeout(3)
                    origin=self.headers.get('Origin')
                    if origin and urlsplit(origin).netloc!=self.headers.get('Host'):raise ValueError('Origin')
                    if self.path!='/perform':raise ValueError('Unknown action')
                    size=int(self.headers.get('Content-Length','0'))
                    if not 0<size<=1024:raise ValueError('Command size')
                    command=json.loads(self.rfile.read(size))
                    if not isinstance(command,dict):raise ValueError('Command schema')
                    if command.get('npc')=='omni_acrobat' and omni is not None:
                        omni.request_reset(command.get('clip'),command.get('reset'));selection['omni']=True
                    else:
                        moves.request(command.get('npc'),command.get('clip'),command.get('reset'));selection['omni']=False
                    self.reply(202,b'{"accepted":true}')
                except (ValueError,TypeError) as error:self.reply(400,json.dumps(dict(error=str(error)),ensure_ascii=False).encode())
                except (BrokenPipeError,ConnectionResetError):pass
        self.server=ThreadingHTTPServer(('127.0.0.1',port),Handler);self.server.daemon_threads=True
        self.worker=threading.Thread(target=self.server.serve_forever,daemon=True,name='skills-http')
    def start(self):self.worker.start()
    def close(self):self.server.shutdown();self.server.server_close();self.worker.join(timeout=3)
