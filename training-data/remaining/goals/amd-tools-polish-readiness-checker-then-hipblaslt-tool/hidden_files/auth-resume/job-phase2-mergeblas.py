#!/usr/bin/env python3
"""Build a merged rocBLAS install for dual-arch (gfx1201 + gfx1010)
processes: our from-source librocblas (serves both), our gfx1010
Tensile subdir, plus stock's flat lazy gfx1201 Tensile files. Then
test the exact C2 perplexity command against it."""
import os, subprocess
os.nice(10)

def sh(cmd, timeout=1200):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()

M = "/mnt/nvme-stage/auth-work/rocblas-merged"
rc, out = sh(f"""
set -e
rm -rf {M}
mkdir -p {M}/lib/rocblas/library
cp -a ~/rocblas-gfx1010-install/lib/librocblas.so* {M}/lib/
cp -a ~/rocblas-gfx1010-install/lib/rocblas/library/gfx1010 {M}/lib/rocblas/library/
cp -a /opt/rocm-7.2.4/lib/rocblas/library/*gfx1201* {M}/lib/rocblas/library/
cp -a /opt/rocm-7.2.4/lib/rocblas/library/TensileLibrary.dat {M}/lib/rocblas/library/ 2>/dev/null || true
ls /opt/rocm-7.2.4/lib/rocblas/library/ | grep -v gfx | head
ls {M}/lib/rocblas/library/ | head; du -sh {M}
""")
print(out[-800:])

RPC = "~/src/llama.cpp/build-hip-rpc-dual/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0,1"
env["LD_LIBRARY_PATH"] = (f"{M}/lib:" + RPC + ":" +
                          env.get("LD_LIBRARY_PATH", ""))
p = subprocess.run(
    f"{RPC}/llama-perplexity -m {MODEL} "
    "-f /mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 --chunks 4 "
    "-ngl 99 --split-mode layer --tensor-split 2,1 --n-cpu-moe 34",
    shell=True, env=env, capture_output=True, text=True, timeout=1200)
print(f"merged perplexity rc={p.returncode}")
for line in (p.stderr + p.stdout).splitlines()[-6:]:
    print(line[:200])
print("=== done ===")
