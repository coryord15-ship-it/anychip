import subprocess, json, urllib.request
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
OUT="~/qtip-2026"
pid=open(OUT+"/server.pid").read().strip()
print("FINAL_PID", pid, "ALIVE", run(f"kill -0 {pid} 2>/dev/null && echo yes || echo NO"))
print("CMDLINE", run(f"tr '\\0' ' ' < /proc/{pid}/cmdline"))
print("ENV", run(f"tr '\\0' '\\n' < /proc/{pid}/environ | grep -E 'HIP_VISIBLE|TENSILE|HIPBLASLT'"))
try:
    with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=15) as r: print("HEALTH", r.status, r.read().decode()[:60])
except Exception as e: print("HEALTH_ERR", str(e)[:80])
payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: 2+2 equals what?"}],"temperature":0.0,"max_tokens":32}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=600) as r: dd=json.loads(r.read().decode())
    print("FINAL_SMOKE", json.dumps(dd["choices"][0]["message"].get("content")))
except Exception as e: print("SMOKE_ERR", str(e)[:100])
print("LOG_DEV", run(f"grep -iE 'ggml|vram|memory.*miB|device' {OUT}/server3.log | head -6 | cut -c1-180"))
print("NET", run("ss -tpn 2>/dev/null | grep llama-server || echo no-established-server-connections"))
print("[done] qtip-close")
