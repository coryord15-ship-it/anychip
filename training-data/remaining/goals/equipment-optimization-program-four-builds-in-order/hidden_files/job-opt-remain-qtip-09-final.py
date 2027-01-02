import subprocess, json, urllib.request, os, time
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
OUT="~/qtip-2026"
print("ALL_SERVERS", run("pgrep -af llama-server"))
print("PIDFILE", open(OUT+"/server.pid").read().strip())
print("PORT_OWNER", run("ss -tlnp 2>/dev/null | grep 8080 || echo none"))
print("SERVER2_LOG_TAIL", run(f"tail -4 {OUT}/server2.log | cut -c1-180"))
print("SERVER1_LOG_TAIL", run(f"tail -4 {OUT}/server.log | cut -c1-180"))
try:
    t0=time.time()
    with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=20) as r: print("HEALTH", r.status, r.read().decode()[:60], f"{time.time()-t0:.1f}s")
except Exception as e: print("HEALTH_ERR", str(e)[:100])
payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: the capital of Japan and nothing else."}],"temperature":0.0,"max_tokens":64}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
try:
    t0=time.time()
    with urllib.request.urlopen(req, timeout=900) as r: d=json.loads(r.read().decode())
    print("SMOKE", json.dumps(d["choices"][0]["message"].get("content")), "finish", d["choices"][0].get("finish_reason"), "usage", d.get("usage"), f"secs={time.time()-t0:.1f}")
except Exception as e: print("SMOKE_ERR", str(e)[:150])
res=json.load(open(OUT+"/results.json"))
print("RESULTS_COUNT", len(res), "SCORE", sum(1 for e in res.values() if e.get("pass")))
for k in sorted(res):
    e=res[k]; u=e.get("usage") or {}
    print("ROW", k, "| key", e.get("key"), "| extracted", e.get("extracted"), "| pass", e.get("pass"), "| finish", e.get("finish"), "| secs", e.get("secs"), "| completion_tokens", u.get("completion_tokens"), "| net", e.get("net_nonloopback"))
print("NET_SERVER", run("ss -tpn 2>/dev/null | grep llama-server || echo no-established-server-connections"))
print("[done] qtip-final")
