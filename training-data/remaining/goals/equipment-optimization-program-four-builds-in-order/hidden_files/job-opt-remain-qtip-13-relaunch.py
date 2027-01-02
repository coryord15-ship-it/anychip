import subprocess, os, time, json, urllib.request
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
OUT="~/qtip-2026"
print("STATE", run("pgrep -af llama-server | grep -v pgrep || echo NO_SERVER"))
print("LOG3_TAIL", run(f"tail -6 {OUT}/server3.log | cut -c1-200"))
print("AGENT_CURRENT", run("curl -s http://127.0.0.1:8799/ping | head -c 200"))
print("DMESG_TAIL", run("dmesg 2>/dev/null | tail -3 | cut -c1-160 || echo dmesg-unavailable"))
env=dict(os.environ)
env["HIP_VISIBLE_DEVICES"]="0"; env["TENSILE_AUTO_GSU_ALGO"]="1"
env["HIPBLASLT_TENSILE_LIBPATH"]="~/hipblaslt-override/library"; env["HF_HUB_OFFLINE"]="1"
cmd=["~/src/llama.cpp/build-hip-mgr/bin/llama-server",
 "-m","~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
 "-ngl","99","--n-cpu-moe","20","-c","131072","-ctk","q8_0","-ctv","q8_0",
 "--host","127.0.0.1","--port","8080"]
logf=open(OUT+"/server4.log","wb")
p=subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=OUT)
open(OUT+"/server.pid","w").write(str(p.pid)); print("NEW_PID", p.pid, flush=True)
ok=False
for i in range(70):
    time.sleep(10)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
            if r.status==200: print(f"[hb] health ok at {(i+1)*10}s", flush=True); ok=True; break
    except Exception as e: print(f"[hb] t={(i+1)*10}s {str(e)[:50]}", flush=True)
print("HEALTH_OK", ok)
payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: the capital of France and nothing else."}],"temperature":0.0,"max_tokens":256}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=900) as r: d=json.loads(r.read().decode())
print("SMOKE", json.dumps(d["choices"][0]["message"].get("content")), "finish", d["choices"][0].get("finish_reason"))
print("NET", run("ss -tpn 2>/dev/null | grep llama-server || echo no-established-server-connections"))
print("[done] qtip-relaunch")
