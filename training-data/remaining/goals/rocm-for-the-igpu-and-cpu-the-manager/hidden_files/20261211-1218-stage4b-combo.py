#!/usr/bin/env python3
"""Stage 4b: fix both stage-4 failures.
(1) rocBLAS: rebuild from source with GPU_TARGETS=
    gfx1036;gfx1201 into a combo side prefix, so ONE
    librocblas serves both cards; the server loads it via
    LD_LIBRARY_PATH (the env-libpath route is proven dead).
    SGEMM-exact check on BOTH devices before any model.
(2) Placement: NO --n-cpu-moe (it overrode the iGPU
    tensors to CPU). Explicit -ot only: layers 0-9 experts
    -> ROCm1 (iGPU), layers 10-39 experts -> CPU, rest on
    the 9070. Placement proven by the server's own buffer
    lines AND by sampling iGPU memory DURING generation."""
import subprocess, time, os, json, urllib.request, threading

WORK = "~/joe-link/gap-probe"
SRC = "~/src/rocm-libraries/projects/rocblas"
BLD = "~/rocblas-combo-build"
PFX = "~/rocblas-combo-install"
SERVER = "~/src/llama.cpp/build-hip-mgr/bin/llama-server"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOG = os.path.join(WORK, "stage4b-server.log")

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

# --- 1. combo rocBLAS build ---
os.makedirs(BLD, exist_ok=True)
cfg = (f"cd {BLD} && cmake {SRC} -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ "
       f"-DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang "
       f"-DGPU_TARGETS='gfx1036;gfx1201' -DAMDGPU_TARGETS='gfx1036;gfx1201' "
       f"-DCMAKE_INSTALL_PREFIX={PFX} -DCMAKE_BUILD_TYPE=Release "
       f"-DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF "
       f"-DROCM_DIR=/opt/rocm 2>&1 | tail -4")
rc, out = run(cfg, 1200)
print(f"COMBO_CONFIGURE rc={rc}: " + out.replace("\n", " | ")[:400], flush=True)
if rc != 0:
    print("DONE_STAGE4B", flush=True)
    raise SystemExit(0)
logpath = os.path.join(WORK, "rocblas-combo-build.log")
t0 = time.time()
with open(logpath, "w") as lf:
    p = subprocess.Popen(f"cmake --build {BLD} -j 16", shell=True, stdout=lf, stderr=subprocess.STDOUT)
    while p.poll() is None:
        el = time.time() - t0
        if el > 4200:
            p.kill()
            print("COMBO_BUILD killed at 4200s cap", flush=True)
            break
        tail = run(f"tail -1 {logpath}", 15)[1][-100:]
        print(f"PROGRESS COMBO_BUILD {int(el)}s: {tail}", flush=True)
        try:
            p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
print(f"COMBO_BUILD_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
if p.returncode != 0:
    print("DONE_STAGE4B", flush=True)
    raise SystemExit(0)
rc, out = run(f"cmake --install {BLD} 2>&1 | tail -2", 900)
print(f"COMBO_INSTALL rc={rc}", flush=True)
rc, out = run(f"ls {PFX}/lib/rocblas/library | grep -c gfx1036; ls {PFX}/lib/rocblas/library | grep -c gfx1201; ls {PFX}/lib/librocblas* | head -2", 60)
print("COMBO_INVENTORY (1036 count | 1201 count | lib): " + out.replace("\n", " | "), flush=True)

# --- 2. SGEMM exact on both devices against the combo lib ---
rc, out = run(f"/opt/rocm/bin/amdclang++ -x hip --offload-arch=gfx1201 -O2 -I/opt/rocm/include {WORK}/sgemm1036b.cpp -o {WORK}/sgemmcombo -L{PFX}/lib -lrocblas -L/opt/rocm/lib -lamdhip64 -Wl,-rpath,{PFX}/lib 2>&1 | tail -2", 300)
print(f"COMBO_HARNESS rc={rc}: " + out[:200], flush=True)
both_ok = False
if rc == 0:
    oks = []
    for dev, name in [("0", "9070"), ("2", "IGPU")]:
        rc2, out2 = run(f"timeout 240 {WORK}/sgemmcombo 2>&1 | grep -E 'SGEMM512' | head -1", 280,
                        {"HIP_VISIBLE_DEVICES": dev, "LD_LIBRARY_PATH": f"{PFX}/lib"})
        print(f"COMBO_SGEMM_{name} rc={rc2}: " + out2[:200], flush=True)
        oks.append("maxerr=0" in out2 and "bad=0" in out2)
    both_ok = all(oks)
print(f"BOTH_SGEMM_EXACT: {both_ok}", flush=True)
if not both_ok:
    print("DONE_STAGE4B", flush=True)
    raise SystemExit(0)

# --- 3. clean gate ---
u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -3", 30)[1]
clean = (0 <= u0 < 1_500_000_000) and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print(f"BASELINE gpu0={u0} gpu1={u1} gpu2={u2} procs=[{procs}] CLEAN_GATE: {'PASS' if clean else 'DIRTY'}", flush=True)
if not clean:
    print("DONE_STAGE4B", flush=True)
    raise SystemExit(0)

# --- 4. server with explicit placement ---
env = dict(os.environ)
env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
env["HIP_VISIBLE_DEVICES"] = "0,2"
env["GGML_MGR_IGPU"] = "1"
env["LD_LIBRARY_PATH"] = f"{PFX}/lib"
cmd = (f"{SERVER} -m {MODEL} -ngl 99 "
       f"-ot 'blk\\.([0-9])\\.ffn_.*_exps=ROCm1' "
       f"-ot 'blk\\.([1-3][0-9])\\.ffn_.*_exps=CPU' "
       f"-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080")
print("SERVER_LDD: " + run(f"LD_LIBRARY_PATH={PFX}/lib ldd {SERVER} | grep rocblas", 30)[1], flush=True)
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
        print("MODELS: " + json.dumps(http("/v1/models", timeout=15))[:240], flush=True)
    except Exception as e:
        print("MODELS_ERR", e, flush=True)
    rc, out = run(f"grep -aiE 'buffer size|offloaded|ggml_cuda_init|ROCm[0-9] buffer' {LOG} | grep -av Tensile | head -12", 30)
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
print("DONE_STAGE4B", flush=True)
