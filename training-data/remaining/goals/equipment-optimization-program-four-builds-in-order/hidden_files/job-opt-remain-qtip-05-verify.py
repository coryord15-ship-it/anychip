import subprocess, json, urllib.request, os
def run(c, t=60):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
OUT="~/qtip-2026"
pid=open(OUT+"/server.pid").read().strip(); print("PID_FILE", pid)
print("PROC", run(f"ps -p {pid} -o pid,etime,cmd --no-headers || echo DEAD"))
print("CMDLINE", run(f"tr '\\0' ' ' < /proc/{pid}/cmdline; echo"))
print("ENVIRON_KEYS", run(f"tr '\\0' '\\n' < /proc/{pid}/environ | grep -E 'HIP_VISIBLE|TENSILE|HIPBLASLT|HF_HUB' || echo none"))
print("DEVLOG", run(f"grep -iE 'device 0|radeon|gfx1201|found.*ROCm' {OUT}/server.log | head -8"))
def get(u, t=30):
    with urllib.request.urlopen(u, timeout=t) as r: return r.status, r.read().decode()
try: print("HEALTH", get("http://127.0.0.1:8080/health"))
except Exception as e: print("HEALTH_ERR", e)
try:
    s,b=get("http://127.0.0.1:8080/v1/models"); print("MODELS", s, b[:400])
except Exception as e: print("MODELS_ERR", e)
payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: the capital of France and nothing else."}],"temperature":0.0,"max_tokens":64}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=600) as r: d=json.loads(r.read().decode())
    print("SMOKE", json.dumps(d["choices"][0]["message"].get("content")), "finish", d["choices"][0].get("finish_reason"), "usage", d.get("usage"))
except Exception as e: print("SMOKE_ERR", e)
print("SS_ALL", run("ss -tpn 2>/dev/null | head -30"))
print("NETWATCH_SERVER_LINES", run(f"ss -tpn 2>/dev/null | grep 'pid={pid}' || echo no-established-lines-for-server-pid"))
print("[done] qtip-verify")
