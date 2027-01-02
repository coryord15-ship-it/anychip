#!/usr/bin/env python3
"""Verify the 35B tok/s, v4 — Cory's call: use ALL available
memory, both GPUs and system RAM. Vulkan build (the proven
multi-device route; HIP multi-device in one process is poisoned
on this box). Layer split across the 9070 XT + 5700 XT weighted
2:1, remaining layers in system RAM. Ladder 28 -> 26 -> 24
offloaded layers. Heartbeats throughout. NVMe shards.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
BENCH = "~/src/llama.cpp/build-vulkan/bin/llama-bench"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

def run(cmd, timeout=120, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU|Used' | head -6; free -g | head -2", 60), flush=True)
for ngl in (28, 26, 24):
    tag = f"v35d-ngl{ngl}"
    log = os.path.join(WORK, tag + ".log")
    run(f"rm -f {log} {log}.done; nohup sh -c 'timeout 2400 {BENCH} -m \"{MODEL}\" -ngl {ngl} -sm layer -ts 2,1 -p 512 -n 128 > {log} 2>&1; touch {log}.done' > /dev/null 2>&1 & echo bg", 60)
    deadline = time.time() + 2500
    while time.time() < deadline and not os.path.exists(log + ".done"):
        time.sleep(45)
        print("HEARTBEAT", tag, run(f"tail -1 {log} 2>/dev/null | cut -c1-90", 60).strip(), flush=True)
    out = run(f"grep -iE 'Vulkan|Radeon|pp512|tg128|error|out of memory|failed' {log} | head -8", 60)
    print(f"NGL{ngl}", out, flush=True)
    if "tg128" in out:
        break
print("DONE_VERIFY_35B_V4", flush=True)
