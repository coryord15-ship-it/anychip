#!/usr/bin/env python3
import os, subprocess
os.nice(10)
RPC = "~/src/llama.cpp/build-hip-rpc-dual/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0,1"
env["LD_LIBRARY_PATH"] = ("~/rocblas-gfx1010-install/lib:" +
                          RPC + ":" + env.get("LD_LIBRARY_PATH", ""))
p = subprocess.run(
    f"{RPC}/llama-perplexity -m {MODEL} "
    "-f /mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 --chunks 4 "
    "-ngl 99 --split-mode layer --tensor-split 2,1 --n-cpu-moe 34",
    shell=True, env=env, capture_output=True, text=True, timeout=1200)
print(f"rc={p.returncode}")
blob = (p.stderr + p.stdout).splitlines()
for line in blob[-14:]:
    print(line[:220])
print("=== done ===")
