#!/usr/bin/env python3
"""Submit a Python job script to the Linux Joe Link agent and wait for it.
Usage: submit.py <script.py> [timeout_s]
Prints job id, then polls /status until done/failed, printing output tail.
"""
import json, os, sys, time, urllib.request

PROXY = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
BASE = "http://<tailscale-ip>:8799"
op = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY}))

def call(path, data=None, timeout=30):
    req = urllib.request.Request(BASE + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"})
    return json.loads(op.open(req, timeout=timeout).read().decode())

def main():
    script = open(sys.argv[1]).read()
    timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 7000
    name = sys.argv[3] if len(sys.argv) > 3 else None
    payload = {"script": script}
    if name:
        payload["name"] = name
    r = call("/submit", payload)
    jid = r["job_id"]
    print("JOB", jid, flush=True)
    t0 = time.time()
    last_hb = 0
    while time.time() - t0 < timeout:
        time.sleep(15)
        try:
            s = call(f"/status?id={jid}")
        except Exception as e:
            print("status err:", e, flush=True)
            continue
        state = s.get("state") or s.get("status")
        tail = s.get("output_tail") or ""
        if state != "running":
            print("STATE", state, flush=True)
            print(tail[-6000:], flush=True)
            return 0 if state == "done" else 1
    print("TIMEOUT waiting for", jid, flush=True)
    return 2

if __name__ == "__main__":
    sys.exit(main())
