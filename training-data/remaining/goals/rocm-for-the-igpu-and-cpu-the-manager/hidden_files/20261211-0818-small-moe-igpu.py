#!/usr/bin/env python3
"""Ask the expert-math question gently: a SMALL MoE model
(Qwen1.5-MoE-A2.7B Chat, Q4_K_M, ~1.9 GB) fully on the iGPU
(-ngl 99), instead of 10 layers of the 35B - the big loads
are a proven hazard that resets the graphics stack and
kills Q-tip's server. Two builds: native gfx1036, then
gfx1030 + the override. Q-tip's health is checked at the
end and reported either way.
"""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
SRC = "~/src/llama.cpp"
DEST = os.path.join(WORK, "qwen1.5-moe-a2.7b-chat-q4_k_m.gguf")
URL = "https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B-Chat-GGUF/resolve/main/qwen1.5-moe-a2.7b-chat-q4_k_m.gguf"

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
            print(f"PROGRESS {label} {int(el)}s", flush=True)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    print(f"{label}_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
    try:
        txt = open(logpath).read()
        print(f"{label}_LOG_TAIL: " + txt[-900:].replace("\n", " | "), flush=True)
    except Exception as e:
        print(f"{label}_LOG_ERR", e, flush=True)

if not (os.path.exists(DEST) and os.path.getsize(DEST) > 1_500_000_000):
    rc, out = run(f"curl -sL --max-time 1500 -o {DEST} \"{URL}\" && ls -la {DEST}", 1560)
    print(f"DOWNLOAD rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
else:
    print("DOWNLOAD: already present", flush=True)

if os.path.exists(DEST) and os.path.getsize(DEST) > 1_500_000_000:
    b36 = os.path.join(SRC, "build-hip-gfx1036/bin/llama-bench")
    streamed(f"timeout 400 {b36} -m {DEST} -ngl 99 -p 128 -n 32",
             "small-moe-native.log", 420, "SMALLMOE_NATIVE", {"HIP_VISIBLE_DEVICES": "2"})
    b30 = os.path.join(SRC, "build-hip-gfx1030/bin/llama-bench")
    streamed(f"timeout 400 {b30} -m {DEST} -ngl 99 -p 128 -n 32",
             "small-moe-ovr.log", 420, "SMALLMOE_OVR",
             {"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
else:
    print("SMALLMOE: model unavailable, skipping benches", flush=True)
print("QTIP_HEALTH: " + run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1], flush=True)
print("DONE_SMALL_MOE", flush=True)
