# post-restart-probe-v20: read-only verification from the
# PC itself -- confirms the two comparison ports are dark
# under agent v2.0 and prints the restart helper's result
# log. Also proves the submit/status round-trip works on
# the new agent (this job running at all is the proof).
import os
import socket
import urllib.request

JOB_DIR = os.getcwd()
AGENT_DIR = os.path.dirname(os.path.dirname(JOB_DIR))

print("=== POST-RESTART PROBE v2.0 ===", flush=True)
for port in (8799, 8800, 8801):
    s = socket.socket()
    s.settimeout(2)
    rc = s.connect_ex(("127.0.0.1", port))
    s.close()
    print("port %d connect_ex: %s (%s)" % (
        port, rc, "ANSWERING" if rc == 0 else "dark"),
        flush=True)
op = urllib.request.build_opener(
    urllib.request.ProxyHandler({}))
for path in ("/watch", "/watch-data"):
    try:
        with op.open("http://127.0.0.1:8799" + path,
                     timeout=5) as r:
            body = r.read()
            print("8799 %s -> %d (%d bytes)" % (
                path, r.status, len(body)), flush=True)
    except Exception as e:
        print("8799 %s -> ERROR %r" % (path, e), flush=True)
result = os.path.join(AGENT_DIR, "restart-v20-result.txt")
print("--- restart-v20-result.txt ---", flush=True)
try:
    with open(result, encoding="utf-8", errors="replace") as f:
        print(f.read(), flush=True)
except OSError as e:
    print("result file unreadable: %r" % (e,), flush=True)
print("=== PROBE DONE ===", flush=True)
