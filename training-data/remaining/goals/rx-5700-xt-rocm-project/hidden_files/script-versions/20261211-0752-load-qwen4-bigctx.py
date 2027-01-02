#!/usr/bin/env python3
"""Reload Qwen4-35B (ROCm HIP-RPC, same split as the current
server) with a VERY LARGE context. Ladder, first healthy wins:
  1) -c 131072, KV q8_0/q8_0, flash-attn on
  2) -c 131072, KV K q8_0 / V f16, no FA flag
  3) -c 65536, KV f16
Each rung: kill prior daemons, start rpc-server (5700,
HIP_VISIBLE_DEVICES=1 + R1 rocBLAS prefix) and llama-server
(9070, HIP_VISIBLE_DEVICES=0), poll health up to 7 min with a
RAM guard. Finish with a live completion + VRAM/RAM report.
"""
import subprocess, time, os

HOME = "~"
BLD = os.path.join(HOME, "src/llama.cpp/build-hip-rpc-dual")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"
NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"
RPC = os.path.join(BLD, "bin/ggml-rpc-server")
SRV = os.path.join(BLD, "bin/llama-server")

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def mem_avail_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    except Exception:
        pass
    return 99.0

def kill_all():
    run("pkill -9 -x llama-server 2>/dev/null; pkill -9 -x ggml-rpc-server 2>/dev/null; sleep 3; echo killed", 40)

def try_rung(name, extra):
    kill_all()
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH={NEWLIB} setsid nohup {RPC} "
        f"-H 127.0.0.1 -p 50052 > qwen4-rpc-hip.log 2>&1 & echo rpc", 30)
    time.sleep(8)
    if not run("pgrep -x ggml-rpc-server | head -1", 30)[1]:
        print(f"RUNG {name}: rpc server died", flush=True)
        return False
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m \"{MODEL}\" -ngl 20 "
        f"--tensor-split 3,2 -t 12 --host 0.0.0.0 --port 8080 --rpc 127.0.0.1:50052 {extra} "
        f"> qwen4-server-hip.log 2>&1 & echo srv", 30)
    t0 = time.time()
    while time.time() - t0 < 420:
        if not run("pgrep -x llama-server | head -1", 30)[1]:
            print(f"RUNG {name}: llama-server died during load", flush=True)
            print("LOG: " + run(f"tail -6 {WORK}/qwen4-server-hip.log", 30)[1].replace("\n", " | ")[:600], flush=True)
            return False
        if mem_avail_gb() < 1.2:
            print(f"RUNG {name}: RAM guard tripped", flush=True)
            return False
        rc, out = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)
        if "ok" in out:
            print(f"RUNG {name}: HEALTHY after {int(time.time()-t0)}s", flush=True)
            return True
        print(f"PROGRESS {name} loading {int(time.time()-t0)}s", flush=True)
        time.sleep(20)
    print(f"RUNG {name}: health timeout", flush=True)
    return False

rungs = [
    ("128k-q8kv-fa", "-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on"),
    ("128k-kq8", "-c 131072 --cache-type-k q8_0 --cache-type-v f16"),
    ("64k-f16", "-c 65536"),
]
winner = None
for name, extra in rungs:
    print("TRYING RUNG:", name, flush=True)
    if try_rung(name, extra):
        winner = name
        break
print("WINNER:", winner, flush=True)
if winner:
    print("CHAT: " + run("curl -s --max-time 240 http://127.0.0.1:8080/v1/chat/completions "
                         "-H 'Content-Type: application/json' "
                         "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? One word.\"}],"
                         "\"max_tokens\":32,\"temperature\":0}' | head -c 300", 260)[1], flush=True)
    print("PROPS: " + run("curl -s --max-time 5 http://127.0.0.1:8080/props | head -c 300", 30)[1], flush=True)
    print("VRAM: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)
    print("RAM: " + run("free -g | head -2", 30)[1].replace("\n", " | "), flush=True)
print("DONE_BIGCTX", flush=True)
