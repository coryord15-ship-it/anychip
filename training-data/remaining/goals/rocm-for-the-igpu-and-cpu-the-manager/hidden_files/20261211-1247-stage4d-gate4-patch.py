#!/usr/bin/env python3
"""Stage 4d: patch #2 (gate 4) + rebuild + rerun the 4c
server config. The patch: inside ggml_backend_cuda_device_
supports_op, at the top of the MUL_MAT/MUL_MAT_ID case
block, accept MUL_MAT_ID outright when GGML_MGR_IGPU is
set - the fallback path underneath is already proven.
The edit is structure-verified in-job: function signature
param name extracted, case label found inside the function,
opening brace within 3 lines; anything unexpected aborts
the patch with the region printed, no edit made."""
import subprocess, time, os, json, urllib.request, threading, re

WORK = "~/joe-link/gap-probe"
SRC = "~/src/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu"
BLD = "~/src/llama.cpp/build-hip-mgr"
PFX = "~/rocblas-combo-install"
SERVER = BLD + "/bin/llama-server"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOG = os.path.join(WORK, "stage4d-server.log")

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

# --- 1. patch ---
lines = open(SRC).read().split("\n")
fstart = next(i for i, l in enumerate(lines) if "ggml_backend_cuda_device_supports_op" in l and "static" in l)
sig = lines[fstart]
m = re.search(r"ggml_tensor \* (\w+)", sig)
param = m.group(1) if m else None
print(f"FUNC line {fstart+1}: {sig.strip()[:130]} PARAM={param}", flush=True)
case_i = next(i for i in range(fstart, min(fstart + 200, len(lines))) if "GGML_OP_MUL_MAT_ID" in lines[i] and "case" in lines[i])
print(f"CASE line {case_i+1}: {lines[case_i].strip()}", flush=True)
brace_i = next(i for i in range(case_i, case_i + 4) if "{" in lines[i])
print(f"BRACE line {brace_i+1}: {lines[brace_i].strip()}", flush=True)
already = any("ggml_mgr_igpu_enabled" in lines[i] for i in range(case_i, case_i + 6))
if param is None or already:
    print(f"PATCH_ABORTED param={param} already={already}", flush=True)
    print("DONE_STAGE4D", flush=True)
    raise SystemExit(0)
indent = " " * (len(lines[brace_i]) - len(lines[brace_i].lstrip()) + 4)
ins = [indent + f"if ({param}->op == GGML_OP_MUL_MAT_ID && ggml_mgr_igpu_enabled()) {{",
       indent + "    return true;",
       indent + "}"]
lines[brace_i + 1:brace_i + 1] = ins
open(SRC, "w").write("\n".join(lines))
print("PATCH2_INSERTED:\n" + "\n".join(lines[case_i:case_i + 8]), flush=True)
rc, out = run("cd ~/src/llama.cpp && git diff --stat", 30)
print("DIFF_STAT: " + out.replace("\n", " | "), flush=True)

# --- 2. rebuild ---
logpath = os.path.join(WORK, "mgr-rebuild2.log")
t0 = time.time()
with open(logpath, "w") as lf:
    p = subprocess.Popen(f"cmake --build {BLD} -j 16", shell=True, stdout=lf, stderr=subprocess.STDOUT)
    while p.poll() is None:
        el = time.time() - t0
        if el > 2400:
            p.kill()
            break
        print(f"PROGRESS REBUILD {int(el)}s", flush=True)
        try:
            p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
print(f"REBUILD_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
if p.returncode != 0:
    rc, out = run(f"grep -aiE 'error' {logpath} | head -6", 30)
    print("BUILD_ERRORS:\n" + out[:900], flush=True)
    print("DONE_STAGE4D", flush=True)
    raise SystemExit(0)

# --- 3. clean gate ---
u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3", 30)[1]
clean = (0 <= u0 < 1_500_000_000) and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print(f"BASELINE gpu0={u0} gpu1={u1} gpu2={u2} CLEAN_GATE: {'PASS' if clean else 'DIRTY'}", flush=True)
if not clean:
    print("DONE_STAGE4D", flush=True)
    raise SystemExit(0)

# --- 4. server, same config as 4c ---
env = dict(os.environ)
env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
env["HIP_VISIBLE_DEVICES"] = "0,2"
env["GGML_MGR_IGPU"] = "1"
env["LD_LIBRARY_PATH"] = f"{PFX}/lib"
cmd = (f"{SERVER} -m {MODEL} -ngl 99 --fit off "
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
    if "ALIVE" not in run(f"kill -0 {pid} 2>/dev/null && echo ALIVE", 15)[1]:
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
    rc, out = run(f"grep -av TensileLibrary {LOG} | tail -14", 30)
    print("SERVER_LOG_TAIL:\n" + out[:1500], flush=True)
run("pkill -f 'llama-server'; sleep 8; pkill -9 -f 'llama-server'; true", 60)
time.sleep(5)
print(f"DRAINED gpu0={gpu_used(0)} gpu1={gpu_used(1)} gpu2={gpu_used(2)}", flush=True)
print("DONE_STAGE4D", flush=True)
