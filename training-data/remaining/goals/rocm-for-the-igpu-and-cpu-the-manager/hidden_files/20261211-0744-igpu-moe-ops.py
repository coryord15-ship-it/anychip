#!/usr/bin/env python3
"""Next diagnostic for the manager goal: can the iGPU run
MoE expert math at all? llama-bench (triple build) with the
35B, iGPU ONLY (HIP_VISIBLE_DEVICES=2), -ngl 10 so 10 layers
of expert matmuls must execute on gfx1036. The live Q-tip
server on the 9070 is NOT touched by the bench rungs.
If the bench runs, retry the expert-seat server WITHOUT
flash-attn (the crash path went through fused-op
resolution); placement proof = iGPU memory rise; timed gen;
champion (47.97) restored if the seat does not beat it.
"""
import subprocess, time, os, json

HOME = "~"
BTRI = os.path.join(HOME, "src/llama.cpp/build-hip-triple")
BD = os.path.join(HOME, "src/llama.cpp/build-hip-rpc-dual")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"
CHAMP = 47.97

def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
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

def kill_servers():
    run("pkill -9 -x llama-server 2>/dev/null; pkill -9 -x ggml-rpc-server 2>/dev/null; sleep 3; echo k", 40)

def wait_health(name, logf, cap=420):
    t0 = time.time()
    while time.time() - t0 < cap:
        if not run("pgrep -x llama-server | head -1", 30)[1]:
            print(f"RUNG {name}: server died", flush=True)
            print("LOGTAIL: " + run(f"tail -4 {WORK}/{logf}", 30)[1].replace("\n", " | ")[:500], flush=True)
            return False
        if mem_avail_gb() < 1.2:
            print(f"RUNG {name}: RAM guard", flush=True)
            return False
        if "ok" in run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]:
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
              "\"max_tokens\":256,\"temperature\":0.7}'", 640)[1]
    try:
        t = json.loads(out).get("timings", {})
        return round(t.get("predicted_per_second", 0), 2), round(t.get("prompt_per_second", 0), 2)
    except Exception:
        return 0.0, 0.0

def gpu2_used():
    out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep 'GPU\\[2\\]'", 30)[1]
    try:
        return round(int(out.split(":")[-1].strip()) / 1e9, 2)
    except Exception:
        return -1.0

bench = os.path.join(BTRI, "bin/llama-bench")
rc, out = run(f"timeout 900 {bench} -m \"{MODEL}\" -ngl 10 -p 128 -n 32 2>&1 | tail -6", 960,
              {"HIP_VISIBLE_DEVICES": "2"})
print(f"BENCH_IGPU_MOE rc={rc}: " + out.replace("\n", " | ")[:900], flush=True)
moe_ok = (rc == 0 and "t/s" in out)
print("MOE_OPS_ON_IGPU:", moe_ok, flush=True)

seat_toks = 0.0
if moe_ok:
    base2 = gpu2_used()
    print(f"IGPU_MEM_BASELINE_GB: {base2}", flush=True)
    srv = os.path.join(BTRI, "bin/llama-server")
    ot = "blk.([0-9]|1[0-9])\\.ffn_.*_exps=ROCm1"
    kill_servers()
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0,2 setsid nohup {srv} -m \"{MODEL}\" -ngl 99 "
        f"-ot \"{ot}\" -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 "
        f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-igpuseat2.log 2>&1 & echo srv", 30)
    if wait_health("expert-seat-nofa", "qwen4-server-igpuseat2.log"):
        print(f"IGPU_MEM_LOADED_GB: {gpu2_used()} (baseline {base2})", flush=True)
        tg, pp = timed_gen()
        print(f"TIMED_GEN[expert-seat-nofa]: tok/s={tg} prompt_tok/s={pp}", flush=True)
        seat_toks = tg
print("SEAT_TOKS:", seat_toks, "CHAMPION:", CHAMP, flush=True)

if seat_toks <= CHAMP:
    print("restoring champion", flush=True)
    kill_servers()
    srvd = os.path.join(BD, "bin/llama-server")
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {srvd} -m \"{MODEL}\" -ngl 99 "
        f"--n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-moe.log 2>&1 & echo srv", 30)
    ok = wait_health("champion-restore", "qwen4-server-moe.log")
    print("CHAMPION_RESTORED:", ok, flush=True)
    if ok:
        tg, pp = timed_gen()
        print(f"TIMED_GEN[champion-restore]: tok/s={tg} prompt_tok/s={pp}", flush=True)
else:
    print("SEAT BEAT THE CHAMPION - leaving it live", flush=True)
print("DONE_IGPU_MOE_OPS", flush=True)
