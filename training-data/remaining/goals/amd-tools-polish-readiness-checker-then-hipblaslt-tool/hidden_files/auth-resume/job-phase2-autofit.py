#!/usr/bin/env python3
"""Show the full llama-fit-params output for the AUTO record."""
import os, subprocess
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-blk_int8el_b16.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
p = subprocess.run(f"{LLAMA}/llama-fit-params -m {MODEL} -c 512",
                   shell=True, env=env, capture_output=True, text=True,
                   timeout=900)
print(f"rc={p.returncode}")
blob = p.stdout + p.stderr
for line in blob.splitlines():
    if any(k in line.lower() for k in ("fit", "ngl", "cpu-moe",
                                       "tensor", "recommend", "param",
                                       "buffer", "memory", "vram")):
        print(line[:250])
print("=== done ===")
