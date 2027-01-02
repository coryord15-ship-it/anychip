import subprocess, os, time, json, urllib.request
OUT="~/qtip-2026"
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
oldpid=open(OUT+"/server.pid").read().strip()
print("KILLING_OLD", oldpid, run(f"kill {oldpid}; sleep 5; kill -0 {oldpid} 2>/dev/null && echo STILL || echo gone"))
# clean invalid ERROR entries (client-timeout artifacts under orphan contention)
res=json.load(open(OUT+"/results.json"))
for k in ("II-13","II-14"):
    if k in res and res[k].get("finish")=="ERROR":
        del res[k]; print("REMOVED_INVALID", k)
json.dump(res, open(OUT+"/results.json","w"), indent=1)
print("RESULTS_NOW", len(res))
env=dict(os.environ)
env["HIP_VISIBLE_DEVICES"]="0"; env["TENSILE_AUTO_GSU_ALGO"]="1"
env["HIPBLASLT_TENSILE_LIBPATH"]="~/hipblaslt-override/library"; env["HF_HUB_OFFLINE"]="1"
cmd=["~/src/llama.cpp/build-hip-mgr/bin/llama-server",
 "-m","~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
 "-ngl","99","--n-cpu-moe","20","-c","131072","-ctk","q8_0","-ctv","q8_0",
 "--host","127.0.0.1","--port","8080"]
logf=open(OUT+"/server2.log","wb")
p=subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=OUT)
open(OUT+"/server.pid","w").write(str(p.pid)); print("NEW_SERVER_PID", p.pid)
ok=False
for i in range(60):
    time.sleep(10)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
            if r.status==200: print(f"[hb] health ok at {(i+1)*10}s"); ok=True; break
    except Exception as e: print(f"[hb] t={(i+1)*10}s {str(e)[:60]}", flush=True)
print("HEALTH_OK", ok)
# speed check: 128-token greedy generation, timed
payload={"model":"qtip","messages":[{"role":"user","content":"Write a detailed paragraph about the history of the railroad in America."}],"temperature":0.0,"max_tokens":128}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
t0=time.time()
with urllib.request.urlopen(req, timeout=600) as r: d=json.loads(r.read().decode())
dt=time.time()-t0; n=d["usage"]["completion_tokens"]
print(f"SPEEDCHECK tokens={n} secs={dt:.1f} tps={n/dt:.1f} finish={d['choices'][0].get('finish_reason')}")
print("NET", run("ss -tpn 2>/dev/null | grep llama-server || echo no-server-connections"))
print("[done] qtip-restart")
