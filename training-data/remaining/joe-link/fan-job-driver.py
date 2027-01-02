import json, time, urllib.request, os, sys

proxy = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
os.environ["http_proxy"] = proxy; os.environ["https_proxy"] = proxy
BASE = "http://<tailscale-ip>:8799"

def get(path):
    req = urllib.request.Request(BASE + path)
    return json.loads(urllib.request.urlopen(req, timeout=30).read().decode())

def busy_job():
    try:
        return get("/ping").get("current_job") or ""
    except Exception as e:
        return f"<ping err {e}>"

# 1. Wait for the agent slot to free up (current occupant: ab2-full).
deadline = time.time() + 55 * 60
while time.time() < deadline:
    cur = busy_job()
    print("current_job:", cur, flush=True)
    if cur == "":
        break
    time.sleep(45)
else:
    print("TIMEOUT waiting for free slot")
    sys.exit(2)

# 2. Submit the fan job.
script = open(os.path.expanduser("~/workspace/joe-link/fan-case-floor80.py")).read()
req = urllib.request.Request(BASE + "/submit",
    data=json.dumps({"name": "fan-case-floor80", "script": script}).encode(),
    headers={"Content-Type": "application/json"})
try:
    print("submit response:", urllib.request.urlopen(req, timeout=30).read().decode()[:300], flush=True)
except Exception as e:
    print("submit raised (known quirk, verify via /ping):", e, flush=True)

# 3. Confirm our job is the current one, then wait for it to finish.
time.sleep(5)
cur = busy_job()
print("current_job after submit:", cur, flush=True)
deadline = time.time() + 10 * 60
while time.time() < deadline:
    st = get("/status")
    print("status:", json.dumps(st)[:500], flush=True)
    if st.get("state") == "finished" and "fan-case" in (st.get("job_id") or ""):
        print("FAN JOB OUTPUT:")
        print(st.get("output_tail", ""))
        sys.exit(0)
    if busy_job() == "" and st.get("state") == "finished":
        # slot free and last finished job should be ours if the id matches loosely
        print("slot free; last status:", json.dumps(st)[:800], flush=True)
        if "fan" in (st.get("job_id") or ""):
            print(st.get("output_tail", ""))
            sys.exit(0)
    time.sleep(20)
print("TIMEOUT waiting for fan job result")
sys.exit(3)
