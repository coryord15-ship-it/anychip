import os, socket, sys, base64, threading
from urllib.parse import urlparse

# HTTP CONNECT tunnel through the runtime egress proxy, for use as an
# ssh ProxyCommand:  ssh -o ProxyCommand="python3 ssh-proxy.py %h %p"
host, port = sys.argv[1], int(sys.argv[2])
p = urlparse(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
auth = ""
if p.username:
    raw = f"{p.username}:{p.password or ''}".encode()
    auth = "Proxy-Authorization: Basic " + base64.b64encode(raw).decode() + "\r\n"

s = socket.create_connection((p.hostname, p.port), timeout=15)
s.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n{auth}\r\n".encode())
buf = b""
while b"\r\n\r\n" not in buf:
    chunk = s.recv(4096)
    if not chunk:
        sys.exit("proxy closed during CONNECT")
    buf += chunk
status = buf.split(b"\r\n", 1)[0].decode(errors="replace")
if " 200 " not in status:
    sys.exit("CONNECT failed: " + status)
rest = buf.split(b"\r\n\r\n", 1)[1]
if rest:
    sys.stdout.buffer.write(rest)
    sys.stdout.buffer.flush()

def pump_in():
    try:
        while True:
            data = sys.stdin.buffer.read1(65536) if hasattr(sys.stdin.buffer, "read1") else sys.stdin.buffer.read(65536)
            if not data:
                break
            s.sendall(data)
    except Exception:
        pass
    try:
        s.shutdown(socket.SHUT_WR)
    except Exception:
        pass

t = threading.Thread(target=pump_in, daemon=True)
t.start()
try:
    while True:
        data = s.recv(65536)
        if not data:
            break
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
except Exception:
    pass
