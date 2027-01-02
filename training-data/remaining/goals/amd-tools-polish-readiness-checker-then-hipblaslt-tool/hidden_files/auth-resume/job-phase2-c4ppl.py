#!/usr/bin/env python3
"""C4 perplexity diagnosis: RPC server on the iGPU (gfx1036, override
+ gfx1036 rocBLAS), rpc-dual perplexity client; capture tails of
both. Then retry with -b 256 -ub 256."""
import os, subprocess, time
os.nice(10)
RPC = "~/src/llama.cpp/build-hip-rpc-dual/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"

env_s = dict(os.environ)
env_s["HIP_VISIBLE_DEVICES"] = "2"
env_s["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
env_s["LD_LIBRARY_PATH"] = ("~/rocblas-gfx1036-install/lib:" +
                            RPC + ":" + env_s.get("LD_LIBRARY_PATH", ""))
srv = subprocess.Popen([f"{RPC}/ggml-rpc-server", "--host",
                        "127.0.0.1", "--port", "50052"],
                       env=env_s, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
time.sleep(20)
print(f"server poll: {srv.poll()}", flush=True)

env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = RPC + ":" + env.get("LD_LIBRARY_PATH", "")

for tag, extra in (("default-batch", ""), ("b256", "-b 256 -ub 256")):
    p = subprocess.run(
        f"{RPC}/llama-perplexity -m {MODEL} "
        "-f /mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 "
        f"--chunks 4 {extra} -ngl 99 --rpc 127.0.0.1:50052 "
        "--tensor-split 9,1 --n-cpu-moe 32",
        shell=True, env=env, capture_output=True, text=True,
        timeout=1200)
    print(f"--- {tag}: rc={p.returncode}", flush=True)
    for line in (p.stderr + p.stdout).splitlines():
        if any(k in line for k in ("PPL", "error", "Error", "fault",
                                   "rocBLAS", "assert")):
            print("   ", line.strip()[:220], flush=True)
    print(f"    server poll after: {srv.poll()}", flush=True)
    if p.returncode == 0:
        break
srv.terminate()
print("=== done ===")
