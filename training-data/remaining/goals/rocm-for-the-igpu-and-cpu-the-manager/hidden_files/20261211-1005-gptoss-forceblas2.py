#!/usr/bin/env python3
"""Force-rocBLAS gpt-oss on the iGPU, retry. The first
attempt's gate caught a dirty baseline - and the dirt was
my own bug: chaining 'pkill -f llama-bench' in one shell
string made that shell kill itself before the server pkill
ran. Fix: one pkill per subprocess call, a self-safe process
check, and a wait-for-drain loop before the gate verdict."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
SRC = "~/src/llama.cpp"
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"
SERVER_MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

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

def restore_qtip():
    srv = os.path.join(SRC, "build-hip-rpc-dual/bin/llama-server")
    launch = (f"HIP_VISIBLE_DEVICES=0 setsid nohup {srv} -m {SERVER_MODEL} -ngl 99 "
              f"--n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 --flash-attn on "
              f"--host 0.0.0.0 --port 8080 > {WORK}/qtip-server.log 2>&1 &")
    run(launch, 30)
    for i in range(14):
        time.sleep(15)
        h = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]
        print(f"RESTORE_POLL {i}: {h}", flush=True)
        if '"ok"' in h:
            print("QTIP_RESTORED: True", flush=True)
            return
    print("QTIP_RESTORED: False", flush=True)

# Unload: separate call per pkill so no shell can kill itself
# before the others run.
run("pkill -9 -f llama-bench", 30)
run("pkill -9 -x llama-server", 30)
run("pkill -9 -x ggml-rpc-server", 30)
# Wait for the memory to actually drain.
drained = False
for i in range(10):
    time.sleep(3)
    u0 = gpu_used(0)
    print(f"DRAIN_POLL {i}: gpu0_9070={u0}", flush=True)
    if 0 <= u0 < 1_500_000_000:
        drained = True
        break
u0, u1, u2 = gpu_used(0), gpu_used(1), gpu_used(2)
procs = run("pgrep -a -f '[l]lama-server|[l]lama-bench|[g]gml-rpc' | head -5", 30)[1]
print(f"BASELINE gpu0_9070={u0} gpu1_5700={u1} gpu2_igpu={u2} procs=[{procs}]", flush=True)
clean = drained and (0 <= u1 < 500_000_000) and (0 <= u2 < 500_000_000) and not procs
print("CLEAN_GATE: " + ("PASS" if clean else "DIRTY_BASELINE"), flush=True)

if clean:
    b30 = os.path.join(SRC, "build-hip-gfx1030/bin/llama-bench")
    e = dict(os.environ)
    e["PATH"] = "/opt/rocm/bin:" + e.get("PATH", "")
    e.update({"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0",
              "GGML_CUDA_FORCE_CUBLAS": "1", "GGML_HIP_FORCE_ROCBLAS": "1"})
    logpath = os.path.join(WORK, "gptoss-forceblas.log")
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(f"timeout 500 {b30} -m {MODEL} -ngl 99 -p 128 -n 32",
                             shell=True, stdout=lf, stderr=subprocess.STDOUT, env=e)
        while p.poll() is None:
            el = time.time() - t0
            if el > 520:
                p.kill()
                break
            print(f"PROGRESS FORCEBLAS {int(el)}s igpu_used={gpu_used(2)}", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    print(f"FORCEBLAS_RC: {p.returncode} elapsed={int(time.time()-t0)}s igpu_used_after={gpu_used(2)}", flush=True)
    try:
        txt = open(logpath).read()
        print("FORCEBLAS_LOG_TAIL: " + txt[-1100:].replace("\n", " | "), flush=True)
    except Exception as ex:
        print("FORCEBLAS_LOG_ERR", ex, flush=True)

run("pkill -9 -f llama-bench", 30)
restore_qtip()
print("DONE_FORCEBLAS2", flush=True)
