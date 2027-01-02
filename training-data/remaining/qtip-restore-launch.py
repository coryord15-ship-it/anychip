import subprocess, os, time, json, signal, sys

HOME = "~"
SERVER = f"{HOME}/src/llama.cpp/build-hip-mgr/bin/llama-server"
MODEL = f"{HOME}/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOG = f"{HOME}/qtip-2026/server-restore-20261215.log"
PIDFILE = f"{HOME}/qtip-2026/server.pid"

ENV = {
    "HIP_VISIBLE_DEVICES": "0",
    "TENSILE_AUTO_GSU_ALGO": "1",
    "HIPBLASLT_TENSILE_LIBPATH": f"{HOME}/hipblaslt-override/library",
    "HF_HUB_OFFLINE": "1",
}
ARGS = ["-m", MODEL, "-ngl", "99", "--n-cpu-moe", "20", "-c", "131072",
        "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", "8080"]

def sh(cmd, timeout=60):
    r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()

def log(msg):
    print(msg, flush=True)

log("=== QTIP RESTORE (fresh job, established champion recipe) ===")
log("time: " + sh("date"))

# ---------- 1. SWEEP: stale processes from tonight's jobs ----------
log("--- sweep ---")
llama_pids = sh("pgrep -x llama-server || true")
blender_pids = sh("pgrep -x blender || true")
rpc_pids = sh("pgrep -f ggml-rpc-server || true")
log(f"llama-server pids: [{llama_pids}]  blender pids: [{blender_pids}]  rpc pids: [{rpc_pids}]")

# A stale llama-server would block the port; terminate ONLY llama-server
# leftovers (our own serving process class), per the job-10 recipe
# (SIGTERM + wait + confirm port free). Nothing else is touched.
if llama_pids:
    for pid in llama_pids.split():
        log(f"terminating stale llama-server {pid}")
        try:
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(20):
        time.sleep(1)
        if not sh("pgrep -x llama-server || true"):
            break
    left = sh("pgrep -x llama-server || true")
    log(f"llama-server after SIGTERM wait: [{left}]")
    if left:
        log("ERROR: stale llama-server survived SIGTERM; aborting rather than force-killing")
        sys.exit(1)

port = sh("ss -tln | grep ':8080' || true")
log(f"port 8080 listeners: [{port}]")
if port:
    log("ERROR: port 8080 occupied by a non-llama-server process; aborting")
    sys.exit(1)

log("--- GPU baseline ---")
log(sh("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used' | head -12"))
log("KFD pids: " + (sh("rocm-smi --showpids 2>/dev/null | grep -A5 'KFD Processes' | tail -3") or "none"))

# ---------- 2. LAUNCH (detached, survives this job) ----------
env = dict(os.environ)
env.update(ENV)
log(f"--- launching ---\n{SERVER} {' '.join(ARGS)}\nenv: {ENV}")
logf = open(LOG, "ab")
proc = subprocess.Popen([SERVER] + ARGS, env=env, stdout=logf, stderr=subprocess.STDOUT,
                        start_new_session=True, cwd=HOME)
with open(PIDFILE, "w") as f:
    f.write(str(proc.pid))
log(f"server PID: {proc.pid}  (pidfile {PIDFILE}, log {LOG})")

# ---------- 3. HEALTH WAIT + NETWORK WATCH ----------
def conns_of(pid):
    out = sh(f"ss -tpn 2>/dev/null | grep 'pid={pid},' || true")
    return [ln for ln in out.splitlines() if "ESTAB" in ln]

health_ok = False
net_hits = []
t0 = time.time()
while time.time() - t0 < 480:
    if proc.poll() is not None:
        log(f"ERROR: server exited early, rc={proc.returncode}. Log tail:")
        log(sh(f"tail -25 {LOG}"))
        sys.exit(1)
    h = sh("curl -s --max-time 4 http://127.0.0.1:8080/health || true")
    est = conns_of(proc.pid)
    if est:
        net_hits.extend(est)
    log(f"[{int(time.time()-t0):4d}s] health: {h[:80] or 'no answer'}  estab conns: {len(est)}")
    if '"status":"ok"' in h.replace(" ", "") or '"status": "ok"' in h:
        health_ok = True
        break
    time.sleep(10)

if not health_ok:
    log("ERROR: health never OK within 480 s. Log tail:")
    log(sh(f"tail -25 {LOG}"))
    sys.exit(1)
log(f"HEALTH OK after {int(time.time()-t0)} s")

# verify the live process really carries the champion cmdline + env
cmdline = sh(f"tr '\\0' ' ' < /proc/{proc.pid}/cmdline")
environ = sh(f"tr '\\0' '\\n' < /proc/{proc.pid}/environ | grep -E 'HIP_VISIBLE_DEVICES|TENSILE_AUTO_GSU_ALGO|HIPBLASLT_TENSILE_LIBPATH|HF_HUB_OFFLINE' | sort")
log(f"live cmdline: {cmdline}")
log(f"live env:\n{environ}")

# ---------- 4. SMOKE: a real completion ----------
log("--- smoke completion ---")
payload = json.dumps({
    "model": "qwen4",
    "messages": [{"role": "user", "content": "What is the capital of France? Answer with just the city name."}],
    "temperature": 0, "max_tokens": 64,
})
t1 = time.time()
smoke_raw = sh("curl -s --max-time 900 -X POST http://127.0.0.1:8080/v1/chat/completions "
               "-H 'Content-Type: application/json' -d " + subprocess.list2cmdline([payload]), timeout=920)
smoke_s = round(time.time() - t1, 1)
answer, tps = "", None
try:
    d = json.loads(smoke_raw)
    answer = d["choices"][0]["message"]["content"].strip()
    tps = d.get("timings", {}).get("predicted_per_second")
except Exception:
    log("smoke raw response (unparsed): " + smoke_raw[:500])
log(f"smoke answer: {answer!r}  (wall {smoke_s} s, gen speed {tps} tok/s)")

# ---------- 5. FINAL NETWORK WATCH + STATE ----------
est = conns_of(proc.pid)
if est:
    net_hits.extend(est)
log(f"--- network watch ---\nestablished conns seen during load+smoke: {len(net_hits)}")
for ln in net_hits:
    log("  CONN: " + ln)
allss = sh(f"ss -tpn 2>/dev/null | grep 'pid={proc.pid},' || true")
log("final ss lines for server pid (any state): " + (allss or "none"))
log("--- VRAM after load ---")
log(sh("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[0\\].*Used' | head -3"))
log(f"final health: " + sh("curl -s --max-time 5 http://127.0.0.1:8080/health"))
log(f"=== QTIP RESTORE DONE — server PID {proc.pid} LEFT UP ===")
