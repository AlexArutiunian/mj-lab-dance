"""ADB reverse TCP bridge for Quest controls and tracking, loopback only.

adb reverse tcp:10085 tcp:10085; adb forward tcp:10082 tcp:10082
"""
import socket
from .quest_controls import PACKET
from .quest_tracking import PACKET as BODY_PACKET


def receive_exact(client,length):
    data=bytearray()
    while len(data)<length:
        part=client.recv(length-len(data))
        if not part:raise EOFError
        data.extend(part)
    return bytes(data)


def main():
    server=socket.socket();server.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    server.bind(('127.0.0.1',10085));server.listen(2)
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    print('Quest USB control/tracking bridge on TCP10085',flush=True)
    try:
        while True:
            client,_=server.accept();client.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            print('Quest USB tracking connected',flush=True)
            try:
                while True:
                    magic=receive_exact(client,4)
                    if magic==b'G1VC':
                        packet=magic+receive_exact(client,PACKET.size-4)
                        _,view,*_=PACKET.unpack(packet);port=10084 if view==2 else 10083
                    elif magic==b'G1BT':
                        packet=magic+receive_exact(client,BODY_PACKET.size-4);port=10081
                    else:break
                    sender.sendto(packet,('127.0.0.1',port))
            except (EOFError,OSError):pass
            finally:client.close()
    finally:server.close();sender.close()


if __name__=='__main__':main()
