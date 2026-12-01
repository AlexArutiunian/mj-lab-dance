"""One shared, bounded SSH connection for independent stateless planner calls."""
import atexit,hashlib,json,os,select,shlex,subprocess,threading
from functools import lru_cache
from pathlib import Path
import numpy as np


class RemotePlannerSession:
    def __init__(self,path):
        target=os.environ.get('G1_PLANNER_SSH','alpc@192.168.0.109')
        python=os.environ.get('G1_PLANNER_REMOTE_PYTHON','/home/alpc/local-ai-shell/app/.venv-remote-voice/bin/python')
        script=os.environ.get('G1_PLANNER_REMOTE_WORKER','/home/alpc/.cache/g1-policies/sonic-low-latency/remote_planner_worker.py')
        self.lock=threading.Lock();self.broken=False
        self.process=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=3','-o','ServerAliveInterval=2','-o','ServerAliveCountMax=2',target,shlex.join(['env','CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES='+os.environ.get('G1_PLANNER_REMOTE_GPU','0'),python,'-u',script])],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,text=True,bufsize=1)
        atexit.register(self.close)
        try:
            ready=self.receive(30)
            with Path(path).open('rb') as stream:expected=hashlib.file_digest(stream,'sha256').hexdigest()
            if ready.get('protocol')!=1 or not ready.get('ready') or ready.get('sha256')!=expected:raise RuntimeError('Remote planner protocol/weights mismatch')
        except Exception:self.close();raise
        print('SONIC planner: SSH to '+target+' / GPU 0; physics remains local',flush=True)
    def receive(self,timeout):
        if not select.select([self.process.stdout],[],[],timeout)[0]:raise TimeoutError('Remote planner response timeout')
        line=self.process.stdout.readline()
        if not line:raise ConnectionError('Remote planner disconnected')
        return json.loads(line)
    def run(self,outputs,feed):
        with self.lock:
            if self.broken:raise ConnectionError('Remote planner connection unavailable')
            try:
                self.process.stdin.write(json.dumps({k:v.tolist() for k,v in feed.items()},allow_nan=False)+'\n');self.process.stdin.flush()
                response=self.receive(.5)
                if 'error' in response:raise RuntimeError(response['error'])
                poses=np.asarray(response['poses'],np.float32);count=np.asarray(response['count'],np.int64)
                if poses.ndim!=3 or poses.shape[0]!=1 or poses.shape[2]!=36 or not np.isfinite(poses).all():raise ValueError('Invalid remote planner result')
                if count.size!=1 or not 4<=int(count.item())<=min(64,poses.shape[1]):raise ValueError('Invalid remote planner count')
                return poses,count
            except Exception:self.close();raise
    def close(self):
        self.broken=True
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        for stream in (self.process.stdin,self.process.stdout):
            if stream is not None and not stream.closed:stream.close()


@lru_cache(maxsize=1)
def shared_remote(path):return RemotePlannerSession(path)
