import subprocess, json, urllib.request, os, time
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
OUT="~/qtip-2026"
for i in range(40):
    try:
        t0=time.time()
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=15) as r:
            print(f"[hb] try {i} health {r.status} in {time.time()-t0:.1f}s", flush=True)
            if time.time()-t0 < 5: break
    except Exception as e:
        print(f"[hb] try {i} health err {str(e)[:60]}", flush=True)
    print(run(f"tail -5 {OUT}/server.log | cut -c1-160"), flush=True)
    time.sleep(20)
try:
    with urllib.request.urlopen("http://127.0.0.1:8080/slots", timeout=15) as r:
        slots=json.loads(r.read().decode()); print("SLOTS", [(s.get("id"), s.get("state"), (s.get("task_id"))) for s in slots])
except Exception as e: print("SLOTS_ERR", str(e)[:120])
print("SERVER_LOG_TAIL", run(f"tail -15 {OUT}/server.log | cut -c1-200"))
print("[done] qtip-drain")
