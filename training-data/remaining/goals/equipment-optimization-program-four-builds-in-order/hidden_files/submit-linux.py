#!/usr/bin/env python3
import json, os, sys, time, urllib.request, urllib.error, urllib.parse
BASE = "http://<tailscale-ip>:8799"
def opener():
    proxy = os.environ.get("HTTPS_PROXY") or ""
    if proxy:
        proxy = proxy.rsplit(":", 1)[0] + ":3130"
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener()
def call(method, path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with opener().open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ping":
        print(json.dumps(call("GET", "/ping")))
    elif cmd == "submit":
        path = sys.argv[2]; name = sys.argv[3] if len(sys.argv) > 3 else os.path.splitext(os.path.basename(path))[0]
        with open(path) as f: code = f.read()
        for attempt in range(240):
            try:
                r = call("POST", "/submit", {"name": name, "script": code})
                print("SUBMITTED", json.dumps(r), flush=True)
                jid = r.get("job_id")
                if not jid: sys.exit(1)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode('utf-8','replace')[:200]
                print(f"[{time.strftime('%H:%M:%S')}] submit HTTP {e.code}: {msg}", flush=True)
                if e.code != 409: sys.exit(1)
                time.sleep(30)
        else:
            print("SUBMIT FAILED after retries"); sys.exit(1)
        # poll
        while True:
            time.sleep(20)
            try:
                s = call("GET", "/status?id=" + urllib.parse.quote(jid))
            except Exception as e:
                print("poll err", e, flush=True); continue
            print(f"[{time.strftime('%H:%M:%S')}] state={s.get('state')} tail_chars={len(s.get('output_tail') or '')}", flush=True)
            if s.get("state") in ("done", "finished", "failed", "killed", "error", "dead", "killed-stall"):
                print("=== FINAL STATE:", s.get("state"), "===")
                print(s.get("output_tail") or "")
                break
    elif cmd == "status":
        print(json.dumps(call("GET", "/status?id=" + urllib.parse.quote(sys.argv[2])), indent=1))
