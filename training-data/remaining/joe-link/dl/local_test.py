#!/usr/bin/env python3
"""Local end-to-end smoke test for joe_link_dlm.py — runs entirely on
this machine: a throttled Range-capable HTTP server, the real daemon as
a subprocess, a hard kill -9 mid-download, a cold restart, adoption,
resume, and hash verification. Plus pause/cancel API checks."""
import hashlib, json, os, random, re, signal, subprocess, sys, threading, time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
AREA = os.path.join(HERE, "testarea")
SRC = os.path.join(AREA, "src.bin")
ROOT = os.path.join(AREA, "shared")
SRV_PORT, DLM_PORT = 18797, 18798
SIZE = 40 * 1024 * 1024

data = random.Random(42).randbytes(SIZE)
SHA = hashlib.sha256(data).hexdigest()

class RangeH(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        m = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            b = min(b, SIZE - 1)
            body = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{SIZE}")
            self.send_header("ETag", f'"{SHA}"')
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        for i in range(0, len(body), 65536):
            self.wfile.write(body[i:i + 65536])
            time.sleep(0.01)          # throttle so the kill lands mid-flight

def api(path, payload=None):
    url = f"http://127.0.0.1:{DLM_PORT}{path}"
    if payload is not None:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    else:
        req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())

def start_daemon():
    env = dict(os.environ, JOE_DLM_ROOT=ROOT, JOE_DLM_PORT=str(DLM_PORT))
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "joe_link_dlm.py")],
                         env=env, stdout=open(os.path.join(AREA, "dlm.out"), "ab"),
                         stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            api("/ping"); return p
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("daemon did not come up")

def wait_state(dl_id, states, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = api(f"/dl/status?id={dl_id}")
        if s["state"] in states:
            return s
        time.sleep(1)
    raise RuntimeError(f"timeout waiting {states}, last={s}")

def main():
    os.makedirs(AREA, exist_ok=True)
    with open(SRC, "wb") as f:
        f.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", SRV_PORT), RangeH)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{SRV_PORT}/src.bin"

    print("== phase 1: add + download + hard kill ==", flush=True)
    d = start_daemon()
    added = api("/dl/add", {"url": url, "expected_sha256": SHA})
    dl_id = added["id"]
    print("added:", dl_id, flush=True)
    killed_at = None
    while True:
        s = api(f"/dl/status?id={dl_id}")
        if s["bytes_done"] >= SIZE * 0.35:
            killed_at = s
            break
        if s["state"] in ("complete", "error"):
            raise RuntimeError(f"download finished before kill: {s}")
        time.sleep(0.7)
    print(f"killing daemon at bytes_done={killed_at['bytes_done']} "
          f"chunks={killed_at['chunks_done_count']}", flush=True)
    d.send_signal(signal.SIGKILL)
    d.wait()
    time.sleep(1)

    print("== phase 2: cold restart -> adopt + verify + resume ==", flush=True)
    d = start_daemon()
    s0 = api(f"/dl/status?id={dl_id}")
    print(f"after restart: state={s0['state']} bytes_done={s0['bytes_done']} "
          f"(kill-time {killed_at['bytes_done']})", flush=True)
    assert s0["bytes_done"] == killed_at["bytes_done"], "resume restarted from zero!"
    fin = wait_state(dl_id, ("complete", "error"), timeout=300)
    print("final:", fin["state"], fin["bytes_done"], "/", fin["total_size"], flush=True)
    assert fin["state"] == "complete", fin
    final_path = os.path.join(ROOT, *fin["final_dest"].split("/"))
    got = hashlib.sha256(open(final_path, "rb").read()).hexdigest()
    assert got == SHA, "final hash mismatch"
    print("final file sha256 VERIFIED:", got[:16], "...", flush=True)

    print("== phase 3: pause + cancel ==", flush=True)
    a2 = api("/dl/add", {"url": url})
    id2 = a2["id"]
    time.sleep(1.5)
    p = api("/dl/pause", {"id": id2})
    print("paused state:", p["state"], flush=True)
    assert p["state"] == "paused"
    c = api("/dl/cancel", {"id": id2})
    print("cancelled state:", c["state"], flush=True)
    assert c["state"] == "cancelled"
    part = os.path.join(ROOT, "joe-link-downloads", id2 + ".part")
    assert not os.path.exists(part), "partial not removed on cancel"
    d.terminate(); d.wait(timeout=10)
    srv.shutdown()
    print("LOCAL_TEST_PASS", flush=True)

if __name__ == "__main__":
    main()
