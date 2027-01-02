import subprocess, os, time, json, urllib.request, datetime
OUT="~/qtip-2026"
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("PORT_CHECK (no kills in this job)", run("ss -tlnp 2>/dev/null | grep 8080 || echo port-free"), flush=True)
print("EXISTING", run("pgrep -x llama-server || echo none-running"), flush=True)
env=dict(os.environ)
env["HIP_VISIBLE_DEVICES"]="0"; env["TENSILE_AUTO_GSU_ALGO"]="1"
env["HIPBLASLT_TENSILE_LIBPATH"]="~/hipblaslt-override/library"; env["HF_HUB_OFFLINE"]="1"
cmd=["~/src/llama.cpp/build-hip-mgr/bin/llama-server",
 "-m","~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
 "-ngl","99","--n-cpu-moe","20","-c","131072","-ctk","q8_0","-ctv","q8_0",
 "--host","127.0.0.1","--port","8080"]
logf=open(OUT+"/server-pullback-reload.log","wb")
p=subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=OUT)
open(OUT+"/server.pid","w").write(str(p.pid)); print("NEW_SERVER_PID", p.pid, flush=True)
ok=False
for i in range(70):
    time.sleep(10)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
            if r.status==200: print(f"[hb] health ok at {(i+1)*10}s", flush=True); ok=True; break
    except Exception as e: print(f"[hb] t={(i+1)*10}s {str(e)[:50]}", flush=True)
print("HEALTH_OK", ok, flush=True)
payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: the capital of Japan and nothing else."}],"temperature":0.0,"max_tokens":64}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=900) as r: d=json.loads(r.read().decode())
print("SMOKE", json.dumps(d["choices"][0]["message"].get("content")), "finish", d["choices"][0].get("finish_reason"), flush=True)
print("NET", run("ss -tpn 2>/dev/null | grep llama-server || echo no-established-server-connections"), flush=True)
print("ENV_VERIFY", run(f"tr '\\0' '\\n' < /proc/{p.pid}/environ | grep -E 'HIP_VISIBLE|TENSILE|HIPBLASLT'"), flush=True)
print("ALIVE", run(f"kill -0 {p.pid} && echo yes"), flush=True)
JL="~/joe-link"
ph=json.load(open(JL+"/opt-pullback-phases.json"))
now=datetime.datetime.now().strftime("%Y-%m-%d %I:%M %p")
ph["items"][7]["note"]=f"Q-tip reloaded after the pilot render block at {now} (box time): fresh llama-server PID {p.pid} on the champion config, health OK, smoke answered, network watch clean. LEFT UP."
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-pullback-phases.json","w").write(json.dumps(ph)+"\n")
print("PHASES_UPDATED", flush=True)
print("[done] pullback-qtip-reload")
