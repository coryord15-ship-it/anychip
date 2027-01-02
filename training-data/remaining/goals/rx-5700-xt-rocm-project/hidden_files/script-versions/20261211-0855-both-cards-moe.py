#!/usr/bin/env python3
"""Both cards + expert offload, Cory's pick. Champion to beat:
single-9070 expert offload = 46.11 tok/s (same timed test).
Combo design: RPC split across both cards (dense parts on
both GPUs) + --n-cpu-moe 20 (first 20 layers' experts in RAM)
+ --moe-cache-mib on-card expert cache, 128K ctx, q8 KV, FA.
Rungs: A) split 1,2 cache 1024; B) split 2,5 cache 1024.
A combo rung only replaces the champion if it is FASTER;
otherwise the job restores the champion config at the end.
"""
import subprocess, time, os, json

HOME = "~"
BLD = os.path.join(HOME, "src/llama.cpp/build-hip-rpc-dual")
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
WORK = "~/joe-link/gap-probe"
NEWLIB = HOME + "/rocblas-gfx1010-install/lib:/opt/rocm/lib"
RPC = os.path.join(BLD, "bin/ggml-rpc-server")
SRV = os.path.join(BLD, "bin/llama-server")
CHAMP = 46.11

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

def wait_health(name, logf, cap=420):
    t0 = time.time()
    while time.time() - t0 < cap:
        if not run("pgrep -x llama-server | head -1", 30)[1]:
            print(f"RUNG {name}: llama-server died during load", flush=True)
            print("LOGTAIL: " + run(f"tail -4 {WORK}/{logf}", 30)[1].replace("\n", " | ")[:400], flush=True)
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

def timed_gen_toks():
    out = run("curl -s --max-time 600 http://127.0.0.1:8080/v1/chat/completions "
              "-H 'Content-Type: application/json' "
              "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about a lighthouse keeper who finds a mysterious key.\"}],"
              "\"max_tokens\":256,\"temperature\":0.7}'", 640)[1]
    try:
        d = json.loads(out)
        t = d.get("timings", {})
        return round(t.get("predicted_per_second", 0), 2), round(t.get("prompt_per_second", 0), 2)
    except Exception:
        return 0.0, 0.0

def report(tag):
    print(f"VRAM[{tag}]: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'VRAM Total Used'", 30)[1].replace("\n", " | "), flush=True)
    print(f"RAM[{tag}]: " + run("free -g | head -2", 30)[1].replace("\n", " | "), flush=True)

def start_rpc():
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=1 LD_LIBRARY_PATH={NEWLIB} setsid nohup {RPC} "
        f"-H 127.0.0.1 -p 50052 > qwen4-rpc-hip.log 2>&1 & echo rpc", 30)
    time.sleep(8)
    return bool(run("pgrep -x ggml-rpc-server | head -1", 30)[1])

def rung_combo(name, split, cache_mib):
    kill_all()
    if not start_rpc():
        print(f"RUNG {name}: rpc died at start", flush=True)
        return 0.0
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m \"{MODEL}\" -ngl 99 "
        f"--tensor-split {split} --n-cpu-moe 20 --moe-cache-mib {cache_mib} "
        f"-c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 --rpc 127.0.0.1:50052 > qwen4-server-combo.log 2>&1 & echo srv", 30)
    if wait_health(name, "qwen4-server-combo.log"):
        tg, pp = timed_gen_toks()
        print(f"TIMED_GEN[{name}]: tok/s={tg} prompt_tok/s={pp}", flush=True)
        report(name)
        return tg
    return 0.0

results = {}
for name, split, cache in [("A-split1,2-cache1024", "1,2", 1024), ("B-split2,5-cache1024", "2,5", 1024)]:
    print("TRYING RUNG:", name, flush=True)
    results[name] = rung_combo(name, split, cache)
    if results[name] > CHAMP:
        print(f"COMBO WINS: {name} at {results[name]} tok/s beats champion {CHAMP} - leaving it live", flush=True)
        break
print("RESULTS:", json.dumps(results), "CHAMPION:", CHAMP, flush=True)

best = max(results.values()) if results else 0.0
if best <= CHAMP:
    print("No combo beat the champion - restoring single-card expert offload", flush=True)
    kill_all()
    run(f"cd {WORK} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m \"{MODEL}\" -ngl 99 "
        f"--n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
        f"-t 12 --host 0.0.0.0 --port 8080 > qwen4-server-moe.log 2>&1 & echo srv", 30)
    ok = wait_health("champion-restore", "qwen4-server-moe.log")
    print("CHAMPION_RESTORED:", ok, flush=True)
    if ok:
        tg, pp = timed_gen_toks()
        print(f"TIMED_GEN[champion-restore]: tok/s={tg} prompt_tok/s={pp}", flush=True)
        report("champion-restore")
print("DONE_BOTH_CARDS_MOE", flush=True)
