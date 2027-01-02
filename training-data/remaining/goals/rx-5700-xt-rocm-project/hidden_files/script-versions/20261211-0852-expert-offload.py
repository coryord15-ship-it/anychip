#!/usr/bin/env python3
"""Expert-offload experiment, per the web findings: the fast
partial-offload reports for this model do NOT split by layers.
They keep every layer's dense/attention parts on ONE GPU and
park the MoE experts in system RAM (--n-cpu-moe), because only
a few experts fire per token. Test that recipe on the 9070 XT
alone (build-hip-rpc-dual's llama-server, no RPC) against our
current 25.35 tok/s layer-split server. Ladder:
  A) -ngl 99 --n-cpu-moe 20, 128K ctx, q8 KV, FA
  B) same, 32K ctx
  C) --n-cpu-moe 28, 32K ctx
  D) restore the known-good RPC split server (28 @ 2,5, 128K)
Each rung: health check + the SAME timed 256-token generation
used for the 25.35 measurement + VRAM/RAM report.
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

def wait_health(name, cap=420):
    t0 = time.time()
    while time.time() - t0 < cap:
        if not run("pgrep -x llama-server | head -1", 30)[1]:
            print(f"RUNG {name}: llama-server died during load", flush=True)
            print("LOGTAIL: " + run(f"tail -4 {WORK}/qwen4-server-moe.log 2>/dev/null || tail -4 {WORK}/qwen4-server-hip.log", 30)[1].replace("\n", " | ")[:400], flush=True)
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

def timed_gen():
    out = run("curl -s --max-time 600 http://127.0.0.1:8080/v1/chat/completions "
              "-H 'Content-Type: application/json' "
              "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about a lighthouse keeper who finds a mysterious key.\"}],"
              "\"max_tokens\":256,\"temperature\":0.7}' | python3 -c "
              "'import json,sys; d=json.load(sys.stdin); t=d.get(\"timings\",{}); "
              "print(\"pred_toks:\", t.get(\"predicted_n\"), \"tok/s:\", round(t.get(\"predicted_per_second\",0),2), "
              "\"prompt_tok/s:\", round(t.get(\"prompt_per_second\",0),2))'", 640)[1]
    return out

def report(tag):
    print(f"VRAM[{tag}]: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)
    print(f"RAM[{tag}]: " + run("free -g | head -2", 30)[1].replace("\n", " | "), flush=True)

print("MOE_FLAGS: " + run(f"{SRV} --help 2>&1 | grep -iE 'cpu-moe|moe' | head -8", 60)[1].replace("\n", " | ")[:700], flush=True)

def rung_moe(name, ncmoe, ctx):
    kill_all()
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m \"{MODEL}\" -ngl 99 "
        f"--n-cpu-moe {ncmoe} -c {ctx} --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-moe.log 2>&1 & echo srv", 30)
    if wait_health(name):
        print(f"TIMED_GEN[{name}]: " + timed_gen(), flush=True)
        report(name)
        return True
    return False

winner = None
for name, ncmoe, ctx in [("A-ncmoe20-128k", 20, 131072), ("B-ncmoe20-32k", 20, 32768), ("C-ncmoe28-32k", 28, 32768)]:
    print("TRYING RUNG:", name, flush=True)
    if rung_moe(name, ncmoe, ctx):
        winner = name
        break
print("MOE_WINNER:", winner, flush=True)

if not winner:
    print("ALL MOE RUNGS FAILED - restoring the RPC split server", flush=True)
    kill_all()
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH={NEWLIB} setsid nohup {RPC} "
        f"-H 127.0.0.1 -p 50052 > qwen4-rpc-hip.log 2>&1 & echo rpc", 30)
    time.sleep(8)
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m \"{MODEL}\" -ngl 28 "
        f"--tensor-split 2,5 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 --rpc 127.0.0.1:50052 > qwen4-server-hip.log 2>&1 & echo srv", 30)
    ok = wait_health("restore", 420)
    print("RESTORED:", ok, flush=True)
    if ok:
        print("TIMED_GEN[restore]: " + timed_gen(), flush=True)
        report("restore")
print("DONE_EXPERT_OFFLOAD", flush=True)
