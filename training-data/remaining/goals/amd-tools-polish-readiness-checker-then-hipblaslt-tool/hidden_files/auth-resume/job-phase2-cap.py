#!/usr/bin/env python3
"""GPU-cap probe (Cory's Dec 13, 1:51 AM cap order): measure what the
9070 actually holds at --n-cpu-moe 30 vs 34 for the baseline Q8_0,
and capture this build's exact perf-line format for the eval parser.
"""
import os, re, subprocess, time

os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

for moe in (30, 34):
    p = subprocess.run(
        f"{LLAMA}/llama-cli -m {MODEL} -ngl 99 --n-cpu-moe {moe} "
        "-p 'The city of Paris is the capital of France. The city of "
        "Berlin is the capital of' -n 32 --temp 0 --seed 1234 "
        "--no-warmup", shell=True, env=env, capture_output=True,
        text=True, timeout=1200)
    blob = p.stderr + "\n" + p.stdout
    print(f"===== n-cpu-moe {moe} rc={p.returncode} =====")
    for line in blob.splitlines():
        if re.search(r"buffer size|model size|VRAM|t/s|tokens per second|"
                     r"offload|assigned|ROCm0", line):
            print("  ", line.strip()[:200])
print("=== done ===")
