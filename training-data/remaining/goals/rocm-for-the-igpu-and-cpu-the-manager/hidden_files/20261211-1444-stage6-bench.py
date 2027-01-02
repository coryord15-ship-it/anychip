import subprocess, os, time, json, urllib.request
def run(cmd, timeout=90):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LOG = "~/joe-link/gap-probe/stage6-server.log"
def snap():
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
    vv = " / ".join(l.split(":")[-1].strip() for l in v.split("\n") if l)
    _, fr = run("free -m | sed -n 2p")
    return f"vram[{vv}] ram[{fr.strip()[:55]}]"
def chat(prompt, mt=64):
    body = json.dumps({"messages":[{"role":"user","content":prompt}],"max_tokens":mt,"temperature":0}).encode()
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=body, headers={"Content-Type":"application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode())
    dt = time.time() - t0
    txt = d["choices"][0]["message"]["content"].replace("\n"," ")[:120]
    tm = d.get("timings", {})
    return txt, tm.get("prompt_per_second",0), tm.get("predicted_per_second",0), dt
rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
print("HEALTH: " + ("OK" if "ok" in h else "DOWN"), flush=True)
print("SNAP_BEFORE: " + snap(), flush=True)
try:
    txt, pps, tps, dt = chat("List the planets in order from the Sun, separated by commas.")
    print(f"PROMPT1 pps={pps:.1f} tps={tps:.1f} wall={dt:.1f}s :: {txt}", flush=True)
    print("SNAP_MID: " + snap(), flush=True)
    txt, pps, tps, dt = chat("A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left? Answer with the number and one sentence why.")
    print(f"PROMPT2 pps={pps:.1f} tps={tps:.1f} wall={dt:.1f}s :: {txt}", flush=True)
except Exception as e:
    print("CHAT_ERROR: " + str(e)[:220], flush=True)
print("SNAP_AFTER: " + snap(), flush=True)
rc, out = run(f"grep -av TensileLibrary {LOG} | grep -aiE 'MGRDBG|error|abort' | head -6")
print("LOG_ERR_SCAN: " + (out if out else "(none)"), flush=True)
run("pkill -f '[l]lama-server'")
for i in range(15):
    time.sleep(3)
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if not ps: break
print("SNAP_DRAINED: " + snap(), flush=True)
print("DONE_STAGE6_BENCH", flush=True)
