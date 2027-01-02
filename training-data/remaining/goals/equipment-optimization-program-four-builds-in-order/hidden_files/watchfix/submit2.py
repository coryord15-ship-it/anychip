import sys, os, json, time, urllib.request, urllib.error

proxy = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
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
job = None
for attempt in range(45):
    st, txt = req("POST", "/submit", {"name": name, "script": script})
    print("submit attempt", attempt, st, txt[:200], flush=True)
    if st == 200:
        job = json.loads(txt)["job_id"]; break
    time.sleep(20)
if not job:
    print("NEVER SUBMITTED"); sys.exit(1)
print("JOB", job, flush=True)

last_tail = ""
final = None
for i in range(120):
    time.sleep(5)
    st, txt = req("GET", "/status")
    try:
        d = json.loads(txt)
        if d.get("job_id") == job and d.get("output_tail"):
            last_tail = d["output_tail"]
    except Exception:
        pass
    st, txt = req("GET", "/watch-data")
    try:
        d = json.loads(txt)
        if d.get("current_job") == job and d.get("log_tail"):
            last_tail = d["log_tail"]
        for h in d.get("history", []):
            if h.get("job_id") == job:
                final = h["state"]
    except Exception:
        pass
    if final:
        break
    if i % 6 == 0:
        print(f"[{i}] still running, tail_chars={len(last_tail)}", flush=True)
print("=== FINAL STATE:", final)
print(last_tail[-6000:])
