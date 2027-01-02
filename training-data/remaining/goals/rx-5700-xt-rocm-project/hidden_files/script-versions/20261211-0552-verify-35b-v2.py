#!/usr/bin/env python3
"""Verify the 35B tok/s on the 9070 XT, v2. v1 died by the stall
watchdog: the bench printed nothing for 600s during the long load.
This version runs each bench in the background to a file and
prints HEARTBEAT lines while polling. NVMe shards, HIP build,
HIP_VISIBLE_DEVICES=0. Ladder: 16 -> 14 -> 12 layers.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
BENCH = "~/src/llama.cpp/build-hip1201/bin/llama-bench"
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

for ngl in (16, 14, 12):
    tag = f"v35b-ngl{ngl}"
    log = os.path.join(WORK, tag + ".log")
    run(f"rm -f {log} {log}.done; HIP_VISIBLE_DEVICES=0 nohup sh -c 'timeout 2400 {BENCH} -m \"{MODEL}\" -ngl {ngl} -p 512 -n 128 > {log} 2>&1; touch {log}.done' > /dev/null 2>&1 & echo bg", 60)
    deadline = time.time() + 2500
    while time.time() < deadline and not os.path.exists(log + ".done"):
        time.sleep(45)
        print("HEARTBEAT", tag, run(f"tail -1 {log} 2>/dev/null | cut -c1-90", 60).strip(), flush=True)
    out = run(f"grep -iE 'device 0|pp512|tg128|error|out of memory|failed' {log} | head -6", 60)
    print(f"NGL{ngl}", out, flush=True)
    if "tg128" in out:
        break
print("DONE_VERIFY_35B_V2", flush=True)
