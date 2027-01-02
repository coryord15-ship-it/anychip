import json, os, sys, time, urllib.request
PROXY = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
BASE = "http://<tailscale-ip>:8799"
op = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY}))
def call(path):
    req = urllib.request.Request(BASE + path, headers={"Content-Type": "application/json"})
    return json.loads(op.open(req, timeout=30).read().decode())
jid=sys.argv[1]; timeout=int(sys.argv[2]) if len(sys.argv)>2 else 6900
t0=time.time()
while time.time()-t0 < timeout:
    time.sleep(20)
    try: s=call(f"/status?id={jid}")
    except Exception as e: print("err",e,flush=True); continue
    state=s.get("state") or s.get("status")
    if state!="running":
        print("STATE",state,flush=True); print((s.get("output_tail") or "")[-6000:],flush=True); sys.exit(0 if state=="done" else 1)
print("TIMEOUT",flush=True); sys.exit(2)
