"""Tiny NPC intent relay; no audio, LLM, TTS, ASR or API credentials on laptop."""
import argparse
import select
import socket
import time
import subprocess
import struct
from .npc_world_link import ipc_key, encode, decode


class Relay:
    def __init__(self,remote,bind,local_port=10092,remote_port=10092,reply_port=10094,world_port=10093):
        self.key=ipc_key();self.remote=(remote,remote_port);self.world=('127.0.0.1',world_port)
        self.local=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.local.bind(('127.0.0.1',local_port))
        self.network=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.network.bind((bind,reply_port))
        self.last_local=self.last_remote=-float('inf')
    def tick(self,timeout=.1):
        readable,_,_=select.select([self.local,self.network],[],[],timeout)
        for sock in readable:
            raw,peer=sock.recvfrom(16385)
            try:
                local=sock is self.local
                if not local and peer!=self.remote:continue
                message=decode(self.key,raw,time.monotonic() if local else time.time())
                previous=self.last_local if local else self.last_remote
                if message['stamp']<=previous:continue
                if local:self.last_local=message['stamp']
                else:self.last_remote=message['stamp']
                message['stamp']=time.time() if local else time.monotonic()
                (self.network if local else self.local).sendto(encode(self.key,message),self.remote if local else self.world)
            except (ValueError,TypeError,KeyError,OSError):continue
    def close(self):self.local.close();self.network.close()


class SshRelay:
    def __init__(self,target,local_port=10092,world_port=10093):
        self.key=ipc_key();self.world=('127.0.0.1',world_port)
        self.local=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);self.local.bind(('127.0.0.1',local_port))
        self.pipe=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=5',
            '-o','ServerAliveInterval=10','-o','ServerAliveCountMax=2',target,
            'cd /home/alpc/g1-npc && python3 -u -m handshake.npc_ipc_pipe'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
        self.buffer=bytearray();self.last_local=self.last_remote=-float('inf')
    def tick(self,timeout=.1):
        if self.pipe.poll() is not None:raise ConnectionError('Remote NPC relay disconnected')
        ready,_,_=select.select([self.local,self.pipe.stdout],[],[],timeout)
        for item in ready:
            if item is self.local:
                raw,_=self.local.recvfrom(16385)
                try:
                    message=decode(self.key,raw,time.monotonic())
                    if message['stamp']<=self.last_local:continue
                    self.last_local=message['stamp'];message['stamp']=time.time()
                    wire=encode(self.key,message)
                    packet=memoryview(struct.pack('<I',len(wire))+wire)
                    while packet:
                        written=self.pipe.stdin.write(packet)
                        if not written:raise ConnectionError('Remote IPC input closed')
                        packet=packet[written:]
                    self.pipe.stdin.flush()
                except (ValueError,TypeError,KeyError):continue
            else:
                raw=self.pipe.stdout.read(16388)
                if not raw:raise ConnectionError('Remote NPC pipe closed')
                self.buffer.extend(raw)
                while len(self.buffer)>=4:
                    length=struct.unpack_from('<I',self.buffer)[0]
                    if not 33<=length<=16384:raise ValueError('Invalid remote envelope')
                    if len(self.buffer)<length+4:break
                    wire=bytes(self.buffer[4:4+length]);del self.buffer[:4+length]
                    try:
                        message=decode(self.key,wire,time.time())
                        if message['stamp']<=self.last_remote:continue
                        self.last_remote=message['stamp'];message['stamp']=time.monotonic()
                        self.local.sendto(encode(self.key,message),self.world)
                    except (ValueError,TypeError,KeyError):continue
    def close(self):
        self.local.close();self.pipe.terminate()
        try:self.pipe.wait(timeout=3)
        except subprocess.TimeoutExpired:self.pipe.kill();self.pipe.wait()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote',default='192.168.0.109')
    parser.add_argument('--bind')
    parser.add_argument('--ssh-target',help='Use existing SSH access without opening server firewall ports')
    args=parser.parse_args()
    if args.ssh_target:relay=SshRelay(args.ssh_target)
    elif args.bind:relay=Relay(args.remote,args.bind)
    else:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.connect((args.remote,10092));bind=probe.getsockname()[0]
        relay=Relay(args.remote,bind)
    print('NPC world relay ready; speech and brain run on remote server',flush=True)
    try:
        while True:relay.tick()
    except KeyboardInterrupt:pass
    finally:relay.close()


if __name__=='__main__':main()
