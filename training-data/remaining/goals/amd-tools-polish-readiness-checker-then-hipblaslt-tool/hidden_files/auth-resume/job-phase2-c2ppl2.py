#!/usr/bin/env python3
"""C2 perplexity batch ladder against the merged rocBLAS install:
the dual-arch segfault fires at perplexity's default batch 2048;
try -b 512 and -b 256."""
import os, subprocess
os.nice(10)
RPC = "~/src/llama.cpp/build-hip-rpc-dual/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
M = "/mnt/nvme-stage/auth-work/rocblas-merged"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0,1"
env["LD_LIBRARY_PATH"] = (f"{M}/lib:" + RPC + ":" +
                          env.get("LD_LIBRARY_PATH", ""))

for tag, extra in (("b512", "-b 512 -ub 512"), ("b256", "-b 256 -ub 256")):
    p = subprocess.run(
        f"{RPC}/llama-perplexity -m {MODEL} "
        "-f /mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 "
        f"--chunks 4 {extra} "
        "-ngl 99 --split-mode layer --tensor-split 2,1 "
        "--n-cpu-moe 34",
        shell=True, env=env, capture_output=True, text=True,
        timeout=1200)
    print(f"--- {tag}: rc={p.returncode}", flush=True)
    for line in (p.stderr + p.stdout).splitlines():
        if "PPL" in line or "error" in line.lower() or "fault" in line:
            print("   ", line.strip()[:200], flush=True)
print("=== done ===")
