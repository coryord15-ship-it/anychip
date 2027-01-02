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

# Wait for a free slot between A/B jobs (they run back-to-back; gaps are short).
deadline = time.time() + 14 * 60
submitted = False
while time.time() < deadline:
    cur = busy_job()
    print("current_job:", cur, flush=True)
    if cur == "":
        script = open(os.path.expanduser("~/workspace/joe-link/cpu-snapshot-payload.py")).read()
        req = urllib.request.Request(BASE + "/submit",
            data=json.dumps({"name": "cpu-snapshot", "script": script}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            print("submit response:", urllib.request.urlopen(req, timeout=30).read().decode()[:300], flush=True)
            submitted = True
        except Exception as e:
            print("submit raised:", e, flush=True)
            time.sleep(5)
            continue
        break
    time.sleep(8)

if not submitted:
    print("NO SLOT — snapshot payload never landed")
    sys.exit(2)

time.sleep(4)
deadline = time.time() + 5 * 60
while time.time() < deadline:
    st = get("/status")
    if st.get("state") == "finished" and "cpu-snapshot" in (st.get("job_id") or ""):
        print("SNAPSHOT OUTPUT:")
        print(st.get("output_tail", ""))
        sys.exit(0)
    time.sleep(6)
print("TIMEOUT waiting for snapshot result")
sys.exit(3)
