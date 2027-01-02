#!/usr/bin/env python3
import os, subprocess
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
p = subprocess.run(
    f"{LLAMA}/llama-perplexity -m {MODEL} "
    "-f /mnt/nvme-stage/auth-work/phase2/slices/slice1.txt "
    "-c 512 --chunks 1 -ngl 99 --n-cpu-moe 99",
    shell=True, env=env, capture_output=True, text=True, timeout=900)
print(f"rc={p.returncode}")
blob = p.stderr + p.stdout
for line in blob.splitlines():
    if any(k in line.lower() for k in ("perplexity", "chunk", "token",
                                       "ppl", "error", "fail")):
        print(line[:200])
print("=== done ===")
