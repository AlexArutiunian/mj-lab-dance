"""Remote SSH pipe for opaque signed NPC envelopes; no speech/model processing."""
import select,socket,struct,sys


def exact(stream,size):
    raw=bytearray()
    while len(raw)<size:
        part=stream.read(size-len(raw))
        if not part:raise EOFError
        raw.extend(part)
    return bytes(raw)


def main():
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    sock.bind(('127.0.0.1',10094))
    source=sys.stdin.buffer;target=sys.stdout.buffer
    try:
        while True:
            ready,_,_=select.select([source,sock],[],[],1)
            for item in ready:
                if item is source:
                    length=struct.unpack('<I',exact(source,4))[0]
                    if not 33<=length<=16384:raise ValueError('Envelope bound')
                    sock.sendto(exact(source,length),('127.0.0.1',10092))
                else:
                    raw,_=sock.recvfrom(16385)
                    if len(raw)<=16384:
                        target.write(struct.pack('<I',len(raw))+raw);target.flush()
    except (EOFError,BrokenPipeError,KeyboardInterrupt):pass
    finally:sock.close()


if __name__=='__main__':main()
