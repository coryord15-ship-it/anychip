#!/usr/bin/env python3
"""Stage 4j bench: the server was launched detached by the
launch job. Poll health (bail if the process dies), verify
MGRDBG/buffer lines from its log, canary, timed 1500-token
run with iGPU peak sampling, then kill and verify drain."""
import subprocess, time, os, json, urllib.request, threading

WORK = "~/joe-link/gap-probe"
LOG = os.path.join(WORK, "stage4j-server.log")

def run(cmd, timeout=60):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try:
        return int(out)
    except Exception:
        return -1

def http(path, payload=None, timeout=30):
    req = urllib.request.Request("http://127.0.0.1:8080" + path,
                                 data=json.dumps(payload).encode() if payload else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

rc, out = run("pgrep -f '[l]lama-server' | head -1", 30)
pid = out.strip()
print(f"SERVER_PID: {pid if pid else '(none)'}", flush=True)
healthy = False
t0 = time.time()
while pid and time.time() - t0 < 1200:
    if "ALIVE" not in run(f"kill -0 {pid} 2>/dev/null && echo ALIVE", 15)[1]:
        print(f"SERVER_DIED after {int(time.time()-t0)}s of polling", flush=True)
        break
    try:
        http("/health", timeout=5)
        healthy = True
        break
    except Exception:
        pass
    if int(time.time() - t0) % 60 < 16:
        print(f"PROGRESS WAIT {int(time.time()-t0)}s gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
    time.sleep(15)
print(f"SERVER_HEALTHY: {healthy} gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
rc, out = run(f"grep -a 'MGRDBG' {LOG} | head -8", 30)
print("MGRDBG:\n" + (out[:800] if out else "(none - no scheduler failures)"), flush=True)
if healthy:
    try:
        print("MODELS: " + json.dumps(http("/v1/models", timeout=15))[:240], flush=True)
    except Exception as e:
        print("MODELS_ERR", e, flush=True)
    rc, out = run(f"grep -aiE 'buffer size|offloaded|ggml_cuda_init' {LOG} | grep -av Tensile | head -12", 30)
    print("BUFFER_LINES:\n" + out[:1100], flush=True)
    try:
        can = http("/completion", {"prompt": "The capital of France is", "n_predict": 24, "temperature": 0}, timeout=300)
        print("CANARY_OUT: " + can.get("content", "")[:140].replace("\n", " "), flush=True)
    except Exception as e:
        print("CANARY_ERR", e, flush=True)
    result = {}
    def timed():
        try:
            result["r"] = http("/completion", {"prompt": "Write a detailed explanation of how a diesel engine works, covering the intake, compression, power and exhaust strokes, fuel injection, turbocharging, and common failure modes.",
                                               "n_predict": 1500, "temperature": 0.7, "ignore_eos": True}, timeout=1800)
        except Exception as e:
            result["err"] = str(e)
    th = threading.Thread(target=timed, daemon=True)
    th.start()
    peak2 = 0
    while th.is_alive():
        v = gpu_used(2)
        if v > peak2:
            peak2 = v
        time.sleep(8)
    th.join(timeout=10)
    print(f"IGPU_PEAK_DURING_TIMED: {peak2}", flush=True)
    if "r" in result:
        t = result["r"].get("timings", {})
        print(f"TIMED1500: predicted_per_second={t.get('predicted_per_second')} predicted_n={t.get('predicted_n')} prompt_per_second={t.get('prompt_per_second')}", flush=True)
    else:
        print("TIMED_ERR " + result.get("err", "?"), flush=True)
else:
    rc, out = run(f"grep -av TensileLibrary {LOG} | tail -10", 30)
    print("SERVER_LOG_TAIL:\n" + out[:1300], flush=True)
run("pkill -f 'llama-server'; sleep 8; pkill -9 -f 'llama-server'; true", 60)
time.sleep(5)
print(f"DRAINED gpu0={gpu_used(0)} gpu1={gpu_used(1)} gpu2={gpu_used(2)}", flush=True)
print("DONE_STAGE4J_BENCH", flush=True)
