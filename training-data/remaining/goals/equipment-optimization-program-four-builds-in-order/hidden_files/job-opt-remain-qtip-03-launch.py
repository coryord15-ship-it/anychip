import subprocess, os, time, json, urllib.request
OUT="~/qtip-2026"; os.makedirs(OUT, exist_ok=True)
def run(c, t=30):
    try:
        r=subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t); return (r.stdout+r.stderr).strip()
    except Exception as e: return "ERR "+str(e)
print("[hb] launch start")
print("EXISTING", run("pgrep -af llama-server || echo none"))
env=dict(os.environ)
env["HIP_VISIBLE_DEVICES"]="0"
env["TENSILE_AUTO_GSU_ALGO"]="1"
env["HIPBLASLT_TENSILE_LIBPATH"]="~/hipblaslt-override/library"
env["HF_HUB_OFFLINE"]="1"
cmd=["~/src/llama.cpp/build-hip-mgr/bin/llama-server",
 "-m","~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
 "-ngl","99","--n-cpu-moe","20","-c","131072","-ctk","q8_0","-ctv","q8_0",
 "--host","127.0.0.1","--port","8080"]
print("CMD", " ".join(cmd)); print("ENV_OVERRIDES", {k:env[k] for k in ("HIP_VISIBLE_DEVICES","TENSILE_AUTO_GSU_ALGO","HIPBLASLT_TENSILE_LIBPATH","HF_HUB_OFFLINE")})
logf=open(OUT+"/server.log","wb")
p=subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=OUT)
open(OUT+"/server.pid","w").write(str(p.pid)); print("SERVER_PID", p.pid)
dests=set()
ok=False
for i in range(60):
    time.sleep(10)
    alive = run(f"kill -0 {p.pid} 2>/dev/null && echo alive || echo dead")
    ss = run("ss -tpn 2>/dev/null | grep llama-server || true")
    for line in ss.splitlines():
        parts=line.split()
        for tok in parts:
            if ":" in tok and not tok.startswith("127.0.0.1") and not tok.startswith("[::1]") and "->" not in tok: dests.add(tok)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
            body=r.read().decode(); print(f"[hb] t={ (i+1)*10 }s health {r.status} {body[:100]}"); ok=True; break
    except Exception as e:
        print(f"[hb] t={(i+1)*10}s alive={alive} health not yet: {str(e)[:80]}")
        if alive=="dead": break
print("HEALTH_OK", ok)
tail=run(f"tail -c 3000 {OUT}/server.log")
print("SERVER_LOG_TAIL", tail)
print("DEVICE_ASSERT_9070", "RX 9070 XT" in tail or "RX 9070 XT" in run(f"grep -m2 'Device 0' {OUT}/server.log"))
print("NET_DESTS_NONLOOPBACK_SEEN", sorted(dests) if dests else "none")
print("SS_FINAL", run("ss -tpn 2>/dev/null | grep -E 'llama|:8080' || echo none"))
print("[done] qtip-launch")
