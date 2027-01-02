#!/usr/bin/env python3
"""Isolate the C2 failure: (A) 5700 SOLO in this build (no split),
(B) both visible, split-mode none, main-gpu 1."""
import os, subprocess
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
PROMPT = ("-p 'The city of Paris is the capital of France. The city "
          "of Berlin is the capital of' -n 8 --temp 0 --seed 1234 "
          "--no-warmup")

def run(tag, vis, flags):
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = vis
    env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
    p = subprocess.run(f"{LLAMA}/llama-cli -m {MODEL} {flags} {PROMPT}",
                       shell=True, env=env, capture_output=True,
                       text=True, timeout=1200)
    print(f"--- {tag}: rc={p.returncode}")
    blob = p.stderr + "\n" + p.stdout
    for line in blob.splitlines():
        low = line.lower()
        if any(k in low for k in ("failed", "out of memory", "device",
                                  "offload", "generation:")):
            print("   ", line.strip()[:200])
    print(flush=True)

run("A: 5700 solo, moe 40", "1", "-ngl 99 --n-cpu-moe 40")
run("B: both visible, split none, main-gpu 1, moe 40", "0,1",
    "-ngl 99 --split-mode none --main-gpu 1 --n-cpu-moe 40")
print("=== done ===")
