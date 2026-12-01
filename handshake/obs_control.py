"""Local OBS WebSocket v5 control. Credentials stay in the OBS profile."""
import base64,hashlib,json
from pathlib import Path


class Obs:
    def __init__(self):
        import websocket
        config=Path.home()/'.config/obs-studio/plugin_config/obs-websocket/config.json'
        cfg=json.loads(config.read_text()) if config.exists() else {}
        self.ws=websocket.create_connection('ws://127.0.0.1:'+str(cfg.get('server_port',4455)),timeout=4)
        hello=json.loads(self.ws.recv())['d'];identify={'rpcVersion':1,'eventSubscriptions':0}
        if hello.get('authentication'):
            auth=hello['authentication'];password=cfg.get('server_password','')
            secret=base64.b64encode(hashlib.sha256((password+auth['salt']).encode()).digest()).decode()
            identify['authentication']=base64.b64encode(hashlib.sha256((secret+auth['challenge']).encode()).digest()).decode()
        self.ws.send(json.dumps({'op':1,'d':identify}));reply=json.loads(self.ws.recv())
        if reply.get('op')!=2:raise RuntimeError('OBS authentication failed')
        self.seq=0
    def call(self,kind,**data):
        self.seq+=1;request=str(self.seq)
        self.ws.send(json.dumps({'op':6,'d':{'requestType':kind,'requestId':request,'requestData':data}}))
        while True:
            reply=json.loads(self.ws.recv())
            if reply.get('op')==7 and reply['d']['requestId']==request:
                status=reply['d']['requestStatus']
                if not status['result']:raise RuntimeError(kind+': '+status.get('comment','request failed'))
                return reply['d'].get('responseData',{})
    def close(self):self.ws.close()
