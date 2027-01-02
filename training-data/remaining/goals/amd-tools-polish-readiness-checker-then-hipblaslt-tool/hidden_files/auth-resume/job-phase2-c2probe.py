#!/usr/bin/env python3
"""C2 full-log probe: one split attempt, dump the complete load log so
the per-device buffer accounting is visible."""
import os, subprocess
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0,1"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
p = subprocess.run(
    f"{LLAMA}/llama-cli -m {MODEL} -ngl 99 --split-mode layer "
    "--tensor-split 5,1 --n-cpu-moe 34 "
    "-p 'The city of Paris is the capital of France. The city of "
    "Berlin is the capital of' -n 8 --temp 0 --seed 1234 --no-warmup",
    shell=True, env=env, capture_output=True, text=True, timeout=1200)
print(f"rc={p.returncode}")
lines = (p.stderr + "\n" + p.stdout).splitlines()
for i, line in enumerate(lines):
    low = line.lower()
    if any(k in low for k in ("offload", "buffer", "vram", "alloc",
                              "device", "split", "layer", "kv",
                              "graph", "memory")):
        print(f"{i}: {line[:220]}")
print("=== done ===")
