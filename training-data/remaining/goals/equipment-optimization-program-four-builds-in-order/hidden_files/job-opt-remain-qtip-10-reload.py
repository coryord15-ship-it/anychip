import subprocess, os, time, json, urllib.request
OUT="~/qtip-2026"
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("BEFORE", run("pgrep -af llama-server | grep -v pgrep"))
print("TERM", run("pkill -TERM -x llama-server; sleep 20; pgrep -x llama-server || echo all-gone"))
print("KILL_IF_ANY", run("pgrep -x llama-server && (pkill -KILL -x llama-server; sleep 5; echo killed) || echo none-left"))
print("PORT", run("ss -tlnp 2>/dev/null | grep 8080 || echo port-free"))
env=dict(os.environ)
env["HIP_VISIBLE_DEVICES"]="0"; env["TENSILE_AUTO_GSU_ALGO"]="1"
env["HIPBLASLT_TENSILE_LIBPATH"]="~/hipblaslt-override/library"; env["HF_HUB_OFFLINE"]="1"
cmd=["~/src/llama.cpp/build-hip-mgr/bin/llama-server",
 "-m","~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
 "-ngl","99","--n-cpu-moe","20","-c","131072","-ctk","q8_0","-ctv","q8_0",
 "--host","127.0.0.1","--port","8080"]
logf=open(OUT+"/server3.log","wb")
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
payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: the capital of Japan and nothing else."}],"temperature":0.0,"max_tokens":64}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=900) as r: d=json.loads(r.read().decode())
print("SMOKE", json.dumps(d["choices"][0]["message"].get("content")), "finish", d["choices"][0].get("finish_reason"))
payload2={"model":"qtip","messages":[{"role":"user","content":"Write a detailed paragraph about the history of the railroad in America."}],"temperature":0.0,"max_tokens":128}
req2=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload2).encode(), headers={"Content-Type":"application/json"}, method="POST")
t0=time.time()
with urllib.request.urlopen(req2, timeout=900) as r: d2=json.loads(r.read().decode())
dt=time.time()-t0; n=d2["usage"]["completion_tokens"]
print(f"SPEEDCHECK tokens={n} secs={dt:.1f} tps={n/dt:.1f}")
print("DEVLOG", run(f"grep -iE 'device 0|radeon RX|gfx1201' {OUT}/server3.log | head -5"))
print("NET", run("ss -tpn 2>/dev/null | grep llama-server || echo no-established-server-connections"))
print("ALIVE", run(f"kill -0 {p.pid} && echo yes"))
print("[done] qtip-reload")
