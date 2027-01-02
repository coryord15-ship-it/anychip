#!/usr/bin/env python3
"""Stage 4c: the 4b server died inside llama.cpp's model
FIT path before loading anything. Read the crash lines,
read the fit flags from the server binary's own help, and
relaunch the identical placement config with fitting off.
Bail out of the health wait early if the process dies."""
import subprocess, time, os, json, urllib.request, threading

WORK = "~/joe-link/gap-probe"
PFX = "~/rocblas-combo-install"
SERVER = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOG = os.path.join(WORK, "stage4c-server.log")
OLDLOG = os.path.join(WORK, "stage4b-server.log")

def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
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

rc, out = run(f"grep -av TensileLibrary {OLDLOG} | tail -22", 30)
print("STAGE4B_CRASH_TAIL:\n" + out[:1800], flush=True)
rc, out = run(f"{SERVER} --help 2>&1 | grep -iE 'fit' | head -8", 30)
print("FIT_FLAGS: " + out.replace("\n", " | ")[:600], flush=True)
fitflag = "--fit off" if "--fit" in out else ""
print(f"FITFLAG_USED: [{fitflag}]", flush=True)

u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3", 30)[1]
clean = (0 <= u0 < 1_500_000_000) and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print(f"BASELINE gpu0={u0} gpu1={u1} gpu2={u2} procs=[{procs}] CLEAN_GATE: {'PASS' if clean else 'DIRTY'}", flush=True)
if not clean or not fitflag:
    print("DONE_STAGE4C", flush=True)
    raise SystemExit(0)

env = dict(os.environ)
env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
env["HIP_VISIBLE_DEVICES"] = "0,2"
env["GGML_MGR_IGPU"] = "1"
env["LD_LIBRARY_PATH"] = f"{PFX}/lib"
cmd = (f"{SERVER} -m {MODEL} -ngl 99 {fitflag} "
       f"-ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' "
       f"-ot 'blk\\.([1-3][0-9])\\.ffn_.*_exps=CPU' "
       f"-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080")
with open(LOG, "w") as lf:
    srv = subprocess.Popen(f"setsid nohup {cmd} >> {LOG} 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True, env=env)
    pid = srv.communicate()[0].strip()
print(f"SERVER_LAUNCHED pid={pid}", flush=True)
healthy = False
t0 = time.time()
while time.time() - t0 < 900:
    alive = run(f"kill -0 {pid} 2>/dev/null && echo ALIVE", 15)[1]
    if "ALIVE" not in alive:
        print(f"SERVER_DIED after {int(time.time()-t0)}s", flush=True)
        break
    try:
        http("/health", timeout=5)
        healthy = True
        break
    except Exception:
        pass
    if int(time.time() - t0) % 60 < 16:
        print(f"PROGRESS LOAD {int(time.time()-t0)}s gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
    time.sleep(15)
print(f"SERVER_HEALTHY: {healthy} after {int(time.time()-t0)}s gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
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
    rc, out = run(f"grep -av TensileLibrary {LOG} | tail -16", 30)
    print("SERVER_LOG_TAIL:\n" + out[:1600], flush=True)
run("pkill -f 'llama-server'; sleep 8; pkill -9 -f 'llama-server'; true", 60)
time.sleep(5)
print(f"DRAINED gpu0={gpu_used(0)} gpu1={gpu_used(1)} gpu2={gpu_used(2)}", flush=True)
print("DONE_STAGE4C", flush=True)
