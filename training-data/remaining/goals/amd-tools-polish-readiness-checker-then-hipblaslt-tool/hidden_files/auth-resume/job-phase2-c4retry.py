#!/usr/bin/env python3
"""C4 perplexity retry-rate probe: up to 4 attempts, fresh RPC server
each time, b256. Report rc + PPL per attempt."""
import os, subprocess, time
os.nice(10)
RPC = "~/src/llama.cpp/build-hip-rpc-dual/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"

def start_server():
    env_s = dict(os.environ)
    env_s["HIP_VISIBLE_DEVICES"] = "2"
    env_s["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env_s["LD_LIBRARY_PATH"] = (
        "~/rocblas-gfx1036-install/lib:" + RPC + ":" +
        env_s.get("LD_LIBRARY_PATH", ""))
    srv = subprocess.Popen([f"{RPC}/ggml-rpc-server", "--host",
                            "127.0.0.1", "--port", "50052"],
                           env=env_s, stdout=subprocess.DEVNULL,
                           stderr=subprocess.STDOUT)
    time.sleep(20)
    return srv

env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = RPC + ":" + env.get("LD_LIBRARY_PATH", "")

for attempt in range(1, 5):
    srv = start_server()
    p = subprocess.run(
        f"{RPC}/llama-perplexity -m {MODEL} "
        "-f /mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 "
        "--chunks 4 -b 256 -ub 256 -ngl 99 --rpc 127.0.0.1:50052 "
        "--tensor-split 9,1 --n-cpu-moe 32",
        shell=True, env=env, capture_output=True, text=True,
        timeout=1200)
    ppl = None
    for line in (p.stderr + p.stdout).splitlines():
        if "Final estimate: PPL =" in line:
            ppl = line.split("=")[1].strip()
    print(f"attempt {attempt}: rc={p.returncode} ppl={ppl} "
          f"server_poll={srv.poll()}", flush=True)
    srv.terminate()
    time.sleep(3)
    if p.returncode == 0:
        break
print("=== done ===")
