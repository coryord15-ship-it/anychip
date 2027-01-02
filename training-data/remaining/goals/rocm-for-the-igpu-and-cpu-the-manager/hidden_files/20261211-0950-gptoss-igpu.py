#!/usr/bin/env python3
"""gpt-oss-20b (12.1 GB MoE, MXFP4 experts) fully on the iGPU.
Cory approved this with him awake - big iGPU loads have reset
the graphics stack twice before, so: native gfx1036 build
first, then the gfx1030+override build, logs to files, iGPU
memory sampled throughout, and an automatic Q-tip restore
(champion relaunch) at the end if the health check fails."""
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

def igpu_mem():
    rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[2\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    return out if out else "?"

def streamed(cmd, logname, cap, label, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    logpath = os.path.join(WORK, logname)
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf, stderr=subprocess.STDOUT, env=env)
        while p.poll() is None:
            el = time.time() - t0
            if el > cap:
                p.kill()
                break
            print(f"PROGRESS {label} {int(el)}s igpu_used={igpu_mem()}", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    print(f"{label}_RC: {p.returncode} elapsed={int(time.time()-t0)}s igpu_used_after={igpu_mem()}", flush=True)
    try:
        txt = open(logpath).read()
        print(f"{label}_LOG_TAIL: " + txt[-1000:].replace("\n", " | "), flush=True)
    except Exception as e:
        print(f"{label}_LOG_ERR", e, flush=True)

print("MODEL: " + run(f"ls -la {MODEL}", 30)[1], flush=True)
print("BASELINE igpu_used=" + igpu_mem(), flush=True)
b36 = os.path.join(SRC, "build-hip-gfx1036/bin/llama-bench")
streamed(f"timeout 500 {b36} -m {MODEL} -ngl 99 -p 128 -n 32",
         "gptoss-native.log", 520, "GPTOSS_NATIVE", {"HIP_VISIBLE_DEVICES": "2"})
time.sleep(5)
b30 = os.path.join(SRC, "build-hip-gfx1030/bin/llama-bench")
streamed(f"timeout 500 {b30} -m {MODEL} -ngl 99 -p 128 -n 32",
         "gptoss-ovr.log", 520, "GPTOSS_OVR",
         {"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})

health = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]
print("QTIP_HEALTH_AFTER: " + health, flush=True)
if '"ok"' not in health:
    print("QTIP_DOWN: restoring champion", flush=True)
    run("pkill -9 -x llama-server; pkill -9 -x ggml-rpc-server; sleep 3", 60)
    srv = os.path.join(SRC, "build-hip-rpc-dual/bin/llama-server")
    launch = (f"HIP_VISIBLE_DEVICES=0 setsid nohup {srv} -m {SERVER_MODEL} -ngl 99 "
              f"--n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 --flash-attn on "
              f"--host 0.0.0.0 --port 8080 > {WORK}/qtip-server.log 2>&1 &")
    run(launch, 30)
    for i in range(12):
        time.sleep(15)
        h2 = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]
        print(f"RESTORE_POLL {i}: {h2}", flush=True)
        if '"ok"' in h2:
            break
print("DONE_GPTOSS_IGPU", flush=True)
