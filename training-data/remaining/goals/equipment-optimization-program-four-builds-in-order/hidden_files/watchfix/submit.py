import sys, os, json, time, urllib.request

base_https = os.environ["HTTPS_PROXY"]
# PROXY="${HTTPS_PROXY%:*}:3130"
proxy = base_https.rsplit(":", 1)[0] + ":3130"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy}))
BASE = "http://<tailscale-ip>:8799"

def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with opener.open(r, timeout=30) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

name, script_path = sys.argv[1], sys.argv[2]
script = open(script_path).read()
for attempt in range(30):
    st, txt = req("POST", "/submit", {"name": name, "script": script})
    print("submit attempt", attempt, st, txt[:300], flush=True)
    if st == 200:
        job = json.loads(txt)["job_id"]
        break
    time.sleep(20)
else:
    print("NEVER SUBMITTED"); sys.exit(1)

print("JOB", job, flush=True)
# poll status: try a few endpoint shapes once
for path in [f"/status?job_id={job}", f"/job/{job}", f"/status/{job}", "/status"]:
    st, txt = req("GET", path)
    print("probe", path, st, txt[:200], flush=True)
    if st == 200:
        POLL = path
        break
else:
    POLL = None
if POLL:
    for i in range(180):
        time.sleep(10)
        st, txt = req("GET", POLL)
        try:
            d = json.loads(txt)
            if "job_id" in d and d.get("job_id") not in ("", job) and "state" in d:
                pass
            state = d.get("state")
            tail = (d.get("output_tail") or "")[-1500:]
        except Exception:
            state, tail = "?", txt[-500:]
        print(f"[{i}] state={state}", flush=True)
        if state in ("done", "finished", "failed", "killed-cancel", "killed-stall", "error"):
            print("=== FINAL", state); print(tail); break
    else:
        print("poll timeout")
