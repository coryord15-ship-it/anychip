import json, urllib.request, os, time
proxy = os.environ["HTTPS_PROXY"].rsplit(":",1)[0] + ":3130"
op = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy}))
script = "import subprocess\nprint(subprocess.run('rocm-smi 2>&1 | head -10', shell=True, capture_output=True, text=True).stdout)\n"
try:
    req = urllib.request.Request("http://<tailscale-ip>:8799/submit", data=json.dumps({"script": script}).encode(), headers={"Content-Type": "application/json"})
    resp = json.loads(op.open(req, timeout=15).read().decode())
    jid = resp["job_id"]
    for i in range(8):
        time.sleep(3)
        d = json.loads(op.open(urllib.request.Request(f"http://<tailscale-ip>:8799/status?id={jid}"), timeout=15).read().decode())
        if d.get("state") != "running":
            print(d.get("output_tail") or "(empty)"); break
except Exception as e:
    print("AGENT BUSY OR ERROR:", e)
