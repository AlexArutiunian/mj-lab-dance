"""Loopback RTMP to verified YouTube TLS through a local HTTP CONNECT proxy.

No media files, stream keys or traffic logs are written.
"""
import argparse
import socket
import socketserver
import ssl
import threading

HOST = 'a.rtmps.youtube.com'


def upstream(proxy_host, proxy_port):
    connection = socket.create_connection((proxy_host, proxy_port), timeout=10)
    try:
        connection.sendall(f'CONNECT {HOST}:443 HTTP/1.1\r\nHost: {HOST}:443\r\n\r\n'.encode())
        header = bytearray()
        while not header.endswith(b'\r\n\r\n'):
            chunk = connection.recv(1)
            if not chunk or len(header) > 16384:
                raise OSError('Invalid proxy response')
            header.extend(chunk)
        if header.split(b'\r\n')[0].split()[1] != b'200':
            raise OSError('Proxy refused CONNECT')
        connection = ssl.create_default_context().wrap_socket(connection, server_hostname=HOST)
        connection.settimeout(None)
        return connection
    except Exception:
        connection.close()
        raise


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=19350)
    parser.add_argument('--proxy-host', default='127.0.0.1')
    parser.add_argument('--proxy-port', type=int, default=10809)
    args = parser.parse_args()

    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                remote = upstream(args.proxy_host, args.proxy_port)
            except OSError:
                return

            def copy(source, destination):
                try:
                    while True:
                        chunk = source.recv(65536)
                        if not chunk:
                            break
                        destination.sendall(chunk)
                except OSError:
                    pass
                finally:
                    for connection in (source, destination):
                        try:
                            connection.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass

            worker = threading.Thread(target=copy, args=(remote, self.request), daemon=True)
            worker.start()
            copy(self.request, remote)
            worker.join(timeout=2)
            remote.close()

    with Server(('127.0.0.1', args.port), Handler) as server:
        print(f'YouTube TLS tunnel on 127.0.0.1:{args.port}; no recording', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
