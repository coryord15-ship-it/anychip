import json, os, sys, time, urllib.request
proxy = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
os.environ["http_proxy"] = proxy; os.environ["https_proxy"] = proxy
B = "http://<tailscale-ip>:8799"
s = json.loads(urllib.request.urlopen(B + "/status", timeout=15).read())
print("PRE current=", s.get("current_job"), "queue=", s.get("queue"), flush=True)
code = open(os.path.expanduser("~/workspace/joe-link/bat-cleanup-job.py")).read()
req = urllib.request.Request(B + "/jobs", data=json.dumps({"name": "desktop-bat-cleanup", "code": code, "timeout_s": 300}).encode(), headers={"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=30).read())
print("JOB", r, flush=True); jid = r["id"]; last = ""
while True:
    time.sleep(3)
    try:
        d = json.loads(urllib.request.urlopen(f"{B}/jobs/{jid}", timeout=15).read())
    except Exception as e:
        print("poll", e, flush=True); continue
    out = d.get("output_tail") or d.get("output") or ""
    if out != last:
        print(out[len(last):] if out.startswith(last) else out[-8000:], flush=True); last = out
    if d.get("state") in ("done", "failed", "killed", "dead", "timeout"):
        print("FINAL", d.get("state"), d.get("exit_code"), jid, flush=True)
        open(os.path.expanduser("~/workspace/joe-link/bat-cleanup-job.py.out"), "w").write(last)
        break
