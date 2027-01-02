#!/usr/bin/env python3
"""llama e2e, take 3: take 2's numbers (pp 2379, tg 8.6) are far
too low for the 9070 XT — the bench almost certainly ran on the
wrong device. Probe HIP_VISIBLE_DEVICES 0/1/2, identify the 9070
by its numbers and the device line, then run the real stock vs
override comparison on it.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
SIDE = "~/hipblaslt-override/library"
BENCH = "~/src/llama.cpp/build-hip1201/bin/llama-bench"
MODEL = "~/l2r/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"

def run(cmd, timeout=600, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

for dev in ("0", "1", "2"):
    out = run(f"HIP_VISIBLE_DEVICES={dev} timeout 300 {BENCH} -m '{MODEL}' -ngl 99 -p 512 -n 32 2>&1 | grep -iE 'device|pp512|tg32|error|failed' | head -6", 400)
    print(f"DEV{dev}", out, flush=True)
print("DONE_LLAMA_E2E3_PROBE", flush=True)
