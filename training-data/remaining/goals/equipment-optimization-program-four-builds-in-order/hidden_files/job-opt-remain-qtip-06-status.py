import subprocess, json, urllib.request, os
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
OUT="~/qtip-2026"
pid=open(OUT+"/server.pid").read().strip()
print("SERVER_PID", pid, "ALIVE", run(f"kill -0 {pid} 2>/dev/null && echo yes || echo NO"))
try:
    with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=10) as r: print("HEALTH", r.status, r.read().decode()[:80])
except Exception as e: print("HEALTH_ERR", e)
res=json.load(open(OUT+"/results.json")) if os.path.exists(OUT+"/results.json") else {}
print("RESULTS_COUNT", len(res))
for k in sorted(res): e=res[k]; print("RES", k, e.get("extracted"), "key", e.get("key"), "pass", e.get("pass"), "finish", e.get("finish"), "secs", e.get("secs"))
print("RAW_FILES", run(f"ls {OUT}/raw | wc -l"))
print("[done] qtip-status")
