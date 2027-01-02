#!/usr/bin/env python3
"""Reload Qwen4-35B (ROCm HIP-RPC) with MORE layers on the
cards, keeping the 128K context (q8 KV + flash attention).
Working hypothesis from both of tonight's 3,2 loads: the
first tensor-split weight lands on the RPC device (5700 XT),
which is FULL — so its layer count stays at 8 while the 9070
XT takes the growth: -ngl 28 split 2,5 (5700: 8, 9070: 20).
Fallbacks if a rung fails health: mirror split 5,2, then the
known-good -ngl 20 split 3,2 so the service always ends up.
Ends with a timed 256-token generation + VRAM/RAM report.
"""
import subprocess, time, os

HOME = "~"
BLD = os.path.join(HOME, "src/llama.cpp/build-hip-rpc-dual")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"
NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"
RPC = os.path.join(BLD, "bin/ggml-rpc-server")
SRV = os.path.join(BLD, "bin/llama-server")
CTX = "-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on"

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

def try_rung(name, ngl, split):
    kill_all()
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH={NEWLIB} setsid nohup {RPC} "
        f"-H 127.0.0.1 -p 50052 > qwen4-rpc-hip.log 2>&1 & echo rpc", 30)
    time.sleep(8)
    if not run("pgrep -x ggml-rpc-server | head -1", 30)[1]:
        print(f"RUNG {name}: rpc died at start", flush=True)
        return False
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m \"{MODEL}\" -ngl {ngl} "
        f"--tensor-split {split} -t 12 --host 0.0.0.0 --port 8080 --rpc 127.0.0.1:50052 {CTX} "
        f"> qwen4-server-hip.log 2>&1 & echo srv", 30)
    t0 = time.time()
    while time.time() - t0 < 420:
        if not run("pgrep -x llama-server | head -1", 30)[1] or not run("pgrep -x ggml-rpc-server | head -1", 30)[1]:
            print(f"RUNG {name}: a daemon died during load", flush=True)
            print("LOGTAIL: " + run(f"tail -4 {WORK}/qwen4-server-hip.log", 30)[1].replace("\n", " | ")[:400], flush=True)
            return False
        if mem_avail_gb() < 1.2:
            print(f"RUNG {name}: RAM guard", flush=True)
            return False
        rc, out = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)
        if "ok" in out:
            print(f"RUNG {name}: HEALTHY after {int(time.time()-t0)}s", flush=True)
            return True
        print(f"PROGRESS {name} loading {int(time.time()-t0)}s", flush=True)
        time.sleep(20)
    print(f"RUNG {name}: health timeout", flush=True)
    return False

rungs = [("ngl28-split2,5", 28, "2,5"), ("ngl28-split5,2", 28, "5,2"), ("ngl20-split3,2-known-good", 20, "3,2")]
winner = None
for name, ngl, split in rungs:
    print("TRYING RUNG:", name, flush=True)
    if try_rung(name, ngl, split):
        winner = name
        break
print("WINNER:", winner, flush=True)
if winner:
    print("TIMED_GEN: " + run("curl -s --max-time 600 http://127.0.0.1:8080/v1/chat/completions "
                              "-H 'Content-Type: application/json' "
                              "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about a lighthouse keeper who finds a mysterious key.\"}],"
                              "\"max_tokens\":256,\"temperature\":0.7}' | python3 -c "
                              "'import json,sys; d=json.load(sys.stdin); t=d.get(\"timings\",{}); "
                              "print(\"pred_toks:\", t.get(\"predicted_n\"), \"tok/s:\", round(t.get(\"predicted_per_second\",0),2), "
                              "\"prompt_tok/s:\", round(t.get(\"prompt_per_second\",0),2))'", 640)[1], flush=True)
    print("VRAM: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)
    print("RAM: " + run("free -g | head -2", 30)[1].replace("\n", " | "), flush=True)
print("DONE_MORE_LAYERS", flush=True)
