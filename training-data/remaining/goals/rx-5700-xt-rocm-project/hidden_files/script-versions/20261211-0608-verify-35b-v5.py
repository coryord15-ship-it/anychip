#!/usr/bin/env python3
"""Verify the 35B tok/s, v5 — Cory's mix: all three memory types
with headroom, NOT the 9070 maxed. 40 layers total: 12 on the
9070 XT (~9.8 GB of 16), 8 on the 5700 XT (~6.6 GB of 8), 20 in
system RAM (~16 GB of 30). Vulkan build, layer split -ts 3,2,
-ngl 20. Heartbeats. NVMe shards.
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

tag = "v35e-mix"
log = os.path.join(WORK, tag + ".log")
run(f"rm -f {log} {log}.done; nohup sh -c 'timeout 2400 {BENCH} -m \"{MODEL}\" -ngl 20 -sm layer -ts 3,2 -p 512 -n 128 > {log} 2>&1; touch {log}.done' > /dev/null 2>&1 & echo bg", 60)
deadline = time.time() + 2500
while time.time() < deadline and not os.path.exists(log + ".done"):
    time.sleep(45)
    print("HEARTBEAT", tag, run(f"tail -1 {log} 2>/dev/null | cut -c1-90", 60).strip(), flush=True)
print(run(f"grep -iE 'Radeon|pp512|tg128|error|out of memory|failed' {log} | head -8", 60), flush=True)
print(run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used' | head -6", 60), flush=True)
print("DONE_VERIFY_35B_V5", flush=True)
