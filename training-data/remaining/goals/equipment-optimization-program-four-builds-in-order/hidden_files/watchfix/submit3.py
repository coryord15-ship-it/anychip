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
    time.sleep(15)
if not job:
    print("NEVER SUBMITTED"); sys.exit(1)
print("JOB", job, flush=True)

last_tail = ""
final = None
for i in range(600):
    st, txt = req("GET", "/status?job_id=" + job)
    try:
        d = json.loads(txt)
        if d.get("output_tail"):
            last_tail = d["output_tail"]
        stt = d.get("state")
    except Exception:
        stt = "?"
    # history check every ~5s
    if i % 10 == 0:
        st2, txt2 = req("GET", "/watch-data")
        try:
            d2 = json.loads(txt2)
            for h in d2.get("history", []):
                if h.get("job_id") == job:
                    final = h["state"]
        except Exception:
            pass
        if final:
            break
    time.sleep(0.5)
print("=== FINAL STATE:", final)
print(last_tail[-8000:])
