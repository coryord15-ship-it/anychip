#!/usr/bin/env python3
"""Stage 4: Qwen4-35B on the 9070 with 10 layers of expert
tensors placed on the iGPU, patched build, manager flag ON.
Safety/design points:
- Our rocBLAS was built gfx1036-only, so the server must
  NOT load it for the 9070. Instead: stock librocblas +
  ROCBLAS_TENSILE_LIBPATH pointing at a MERGED Tensile dir
  (stock files + our gfx1036 files). Proven first by the
  exact SGEMM harness on BOTH devices with stock libs.
- Q-tip is DOWN by Cory's order and stays down; this server
  is a test, killed at the end, memory drain verified.
- Loaded state verified from the server itself (/v1/models
  + placement lines in its log) before generating."""
import subprocess, time, os, json, urllib.request

WORK = "~/joe-link/gap-probe"
PFX = "~/rocblas-gfx1036-install"
MERGED = "~/rocblas-merged-library"
SERVER = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOG = os.path.join(WORK, "stage4-server.log")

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

# --- 1. merged Tensile dir ---
run(f"rm -rf {MERGED} && cp -r /opt/rocm/lib/rocblas/library {MERGED}", 300)
rc, out = run(f"find {PFX} -path '*rocblas/library*' -iname '*gfx1036*' | head -3; ls {PFX}/lib/rocblas/library 2>/dev/null | head -3", 60)
print("PFX_LIB_SAMPLE: " + out.replace("\n", " | ")[:300], flush=True)
rc, out = run(f"cp -n {PFX}/lib/rocblas/library/*gfx1036* {MERGED}/ 2>/dev/null; ls {MERGED} | wc -l; ls {MERGED} | grep -i gfx1036 | head -5; ls {MERGED} | grep -i gfx1201 | head -3", 120)
print("MERGED: " + out.replace("\n", " | ")[:400], flush=True)

# --- 2. SGEMM exact on both devices, stock librocblas + merged libpath ---
rc, out = run(f"/opt/rocm/bin/amdclang++ -x hip --offload-arch=gfx1201 -O2 -I/opt/rocm/include {WORK}/sgemm1036b.cpp -o {WORK}/sgemmstock -L/opt/rocm/lib -lrocblas -lamdhip64 2>&1 | tail -2", 300)
print(f"STOCK_HARNESS_BUILD rc={rc}: " + out[:200], flush=True)
if rc == 0:
    print("STOCK_LDD: " + run(f"ldd {WORK}/sgemmstock | grep rocblas", 30)[1], flush=True)
    for dev, name in [("0", "9070"), ("2", "IGPU")]:
        rc, out = run(f"ROCBLAS_TENSILE_LIBPATH={MERGED} timeout 240 {WORK}/sgemmstock 2>&1 | grep -av TensileLibrary | grep -E 'SGEMM512|SPOT i=0 ' | head -2",
                      280, {"HIP_VISIBLE_DEVICES": dev})
        print(f"MERGED_SGEMM_{name} rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)

# --- 3. clean gate ---
u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3", 30)[1]
clean = (0 <= u0 < 1_500_000_000) and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print(f"BASELINE gpu0={u0} gpu1={u1} gpu2={u2} procs=[{procs}] CLEAN_GATE: {'PASS' if clean else 'DIRTY'}", flush=True)
if not clean:
    print("DONE_STAGE4", flush=True)
    raise SystemExit(0)

# --- 4. launch the test server ---
env = dict(os.environ)
env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
env["HIP_VISIBLE_DEVICES"] = "0,2"
env["GGML_MGR_IGPU"] = "1"
env["ROCBLAS_TENSILE_LIBPATH"] = MERGED
cmd = (f"{SERVER} -m {MODEL} -ngl 99 --n-cpu-moe 30 "
       f"-ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' "
       f"-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080")
with open(LOG, "w") as lf:
    srv = subprocess.Popen(f"setsid nohup {cmd} >> {LOG} 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True, env=env)
    pid = srv.communicate()[0].strip()
print(f"SERVER_LAUNCHED pid={pid}", flush=True)

healthy = False
t0 = time.time()
while time.time() - t0 < 900:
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
        models = http("/v1/models", timeout=15)
        print("MODELS: " + json.dumps(models)[:300], flush=True)
    except Exception as e:
        print("MODELS_ERR", e, flush=True)
    rc, out = run(f"grep -aiE 'ffn.*exps|ROCm1|override' {LOG} | head -8", 30)
    print("PLACEMENT_LINES:\n" + out[:900], flush=True)
    try:
        can = http("/completion", {"prompt": "The capital of France is", "n_predict": 24, "temperature": 0}, timeout=300)
        print("CANARY_OUT: " + (can.get("content", "")[:160].replace("\n", " ")), flush=True)
    except Exception as e:
        print("CANARY_ERR", e, flush=True)
    try:
        big = http("/completion", {"prompt": "Write a detailed explanation of how a diesel engine works, covering the intake, compression, power and exhaust strokes, fuel injection, turbocharging, and common failure modes.",
                                   "n_predict": 1500, "temperature": 0.7, "ignore_eos": True}, timeout=1800)
        t = big.get("timings", {})
        print(f"TIMED1500: predicted_per_second={t.get('predicted_per_second')} predicted_n={t.get('predicted_n')} prompt_per_second={t.get('prompt_per_second')}", flush=True)
    except Exception as e:
        print("TIMED_ERR", e, flush=True)
    print(f"MEM_AT_END gpu0={gpu_used(0)} gpu2={gpu_used(2)}", flush=True)
else:
    rc, out = run(f"grep -av TensileLibrary {LOG} | tail -14", 30)
    print("SERVER_LOG_TAIL:\n" + out[:1600], flush=True)

run(f"pkill -f 'llama-server' ; sleep 8; pkill -9 -f 'llama-server'; true", 60)
time.sleep(5)
print(f"DRAINED gpu0={gpu_used(0)} gpu1={gpu_used(1)} gpu2={gpu_used(2)} procs=[{run('pgrep -a -f [l]lama | head -3', 30)[1]}]", flush=True)
print("DONE_STAGE4", flush=True)
