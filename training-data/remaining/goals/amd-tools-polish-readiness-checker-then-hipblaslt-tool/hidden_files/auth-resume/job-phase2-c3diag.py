#!/usr/bin/env python3
"""C3 diagnostic: the moe-99 perplexity ran 2,940 s+ without finishing
a single pass report. Distinguish page-in storm vs CPU compute:
time one battery generation and one 512-token perplexity chunk at C3
flags, with vmstat page-in counters around each.
"""
import os, subprocess, time
os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-baseline.gguf"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

os.system("pkill -f llama-perplexity; pkill -f llama-cli; sleep 2")

def vmstat():
    d = {}
    for line in open("/proc/vmstat"):
        k, v = line.split()
        if k in ("pgpgin", "pgfault", "pgmajfault"):
            d[k] = int(v)
    return d

def timed(tag, cmd, timeout):
    v0 = vmstat()
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, env=env, capture_output=True,
                           text=True, timeout=timeout)
        rc, blob = p.returncode, p.stderr + p.stdout
    except subprocess.TimeoutExpired:
        rc, blob = -9, "TIMEOUT"
    dt = time.time() - t0
    v1 = vmstat()
    paged_mb = (v1["pgpgin"] - v0["pgpgin"]) * 4 / 1024
    print(f"--- {tag}: rc={rc} {dt:.0f}s paged_in={paged_mb:.0f} MB "
          f"majfaults={v1['pgmajfault'] - v0['pgmajfault']}", flush=True)
    for line in blob.splitlines():
        if any(k in line for k in ("PPL", "t/s", "per pass", "error",
                                   "failed")):
            print("   ", line.strip()[:180], flush=True)

timed("cli battery1 moe99",
      f"{LLAMA}/llama-cli -m {MODEL} -ngl 99 --n-cpu-moe 99 "
      "-p 'The city of Paris is the capital of France. The city of "
      "Berlin is the capital of' -n 32 --temp 0 --seed 1234 "
      "--no-warmup", 900)
timed("perplexity 1 chunk moe99",
      f"{LLAMA}/llama-perplexity -m {MODEL} -f "
      "/mnt/nvme-stage/auth-work/eval_corpus.txt -c 512 --chunks 1 "
      "-ngl 99 --n-cpu-moe 99", 900)
print("=== done ===")
