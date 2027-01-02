#!/usr/bin/env python3
"""gpt-oss-20b on the iGPU, v2 - Cory's call: unload Q-tip
FIRST so a graphics-stack reset has nothing to kill, bench
native then override, then ALWAYS relaunch the champion
server at the end and verify it answers."""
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

# 1. Clear orphans from the cancelled v1, then unload Q-tip.
run("pkill -9 -f llama-bench; sleep 2", 30)
run("pkill -9 -x llama-server; pkill -9 -x ggml-rpc-server; sleep 3", 60)
print("QTIP_UNLOADED health: " + run("curl -s --max-time 4 http://127.0.0.1:8080/health", 30)[1], flush=True)
print("BASELINE igpu_used=" + igpu_mem() + " | " +
      run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used' | tr '\\n' ' '", 30)[1][:220], flush=True)

# 2. The two benches.
b36 = os.path.join(SRC, "build-hip-gfx1036/bin/llama-bench")
streamed(f"timeout 500 {b36} -m {MODEL} -ngl 99 -p 128 -n 32",
         "gptoss-native.log", 520, "GPTOSS_NATIVE", {"HIP_VISIBLE_DEVICES": "2"})
time.sleep(5)
b30 = os.path.join(SRC, "build-hip-gfx1030/bin/llama-bench")
streamed(f"timeout 500 {b30} -m {MODEL} -ngl 99 -p 128 -n 32",
         "gptoss-ovr.log", 520, "GPTOSS_OVR",
         {"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})

# 3. Always bring Q-tip back.
run("pkill -9 -f llama-bench; sleep 2", 30)
srv = os.path.join(SRC, "build-hip-rpc-dual/bin/llama-server")
launch = (f"HIP_VISIBLE_DEVICES=0 setsid nohup {srv} -m {SERVER_MODEL} -ngl 99 "
          f"--n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 --flash-attn on "
          f"--host 0.0.0.0 --port 8080 > {WORK}/qtip-server.log 2>&1 &")
run(launch, 30)
ok = False
for i in range(14):
    time.sleep(15)
    h = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]
    print(f"RESTORE_POLL {i}: {h}", flush=True)
    if '"ok"' in h:
        ok = True
        break
print("QTIP_RESTORED: " + str(ok), flush=True)
print("DONE_GPTOSS_V2", flush=True)
